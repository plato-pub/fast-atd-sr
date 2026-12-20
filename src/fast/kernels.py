"""New GPU kernels for the K flags (docs/performance/optimization-candidates.md), written in Metal and run on PyTorch tensors
with torch.mps.compile_shader.

K1: fused window attention. One threadgroup per (image, window, head), one thread per query pixel. The kernel reads Q, K and V
straight from the layer's qkv tensor at each pixel's place in the image, so the cyclic shift, the window partition, their
reverses and the copies they make all disappear: a pixel at (y, x) of the shifted image is read from, and written to, row
(y + shift) mod H, column (x + shift) mod W. The position bias comes from the 31 x 31 table and the shift mask from each pixel's
region, both computed inside the kernel. Softmax is computed online over blocks of 32 keys held in threadgroup memory, in fp32.

K1.M1: the same, with the two matrix multiplies (scores = Q Kᵀ and output = P V) done by Metal's 8 x 8 SIMD-group matrix instructions (
simdgroup_matrix, which MLX's own matmul and attention kernels use). Heads are padded from 35 to 40 channels with zeros in
threadgroup memory. Eight SIMD groups of 32 threads each take 32 of the window's 256 queries; keys come in blocks of 16. Each
lane does the softmax of one query row; rows of the output tiles are rescaled in registers (thread_elements, MLX's layout).
K1.Qn and K1.Rn: K1 with several queries per thread, and with fewer registers (docs/performance/k1-window-attention.md).

K2: fused category attention: K1's core, reading and writing pixels through the category sort order (CATEGORY_SRC).
K3: dictionary-attention scores, softmax and argmax in one pass, four threads per pixel (DICT_SRC).
K4: the FFN's middle (GELU, 5 x 5 depthwise convolution, bias, GELU, residual add) in one pass (FFN_SRC).
"""
import torch

WINDOW_SRC = r'''
#include <metal_stdlib>
using namespace metal;

constant constexpr int WS = 16;      // window side
constant constexpr int N  = 256;     // pixels per window
constant constexpr int D  = 35;      // channels per head
constant constexpr int BK = 32;      // keys per block in threadgroup memory
#ifndef BKQ
#define BKQ 16                       // K1.Q2h's key block
#endif
constant constexpr int TB = (2 * WS - 1) * (2 * WS - 1);   // position-bias table rows: 961

inline int region(int s, int size, int shift) {            // calculate_mask's three slices along one axis
    return s < size - WS ? 0 : (s < size - shift ? 1 : 2);
}

template <typename T>
inline void window_attention(device const T* qkv, device T* out, device const T* table,
                             int H, int W, int heads, int shift, float scale,
                             uint g, uint t, threadgroup float* Ks, threadgroup float* Vs, threadgroup float* bias) {
    const int C = heads * D, nwx = W / WS, nw = nwx * (H / WS);
    const int head = g % heads, win = (g / heads) % nw, b = g / (heads * nw);
    const int wy = win / nwx, wx = win % nwx;
    device const T* img = qkv + (long)b * H * W * 3 * C;

#ifdef Q2H
    // K1.Q2h: two queries per thread, t and t + 128, written in K1's own style (separate 1-D arrays); 128 threads
    constexpr int NT = N / 2;
    for (int e = t; e < TB; e += NT) bias[e] = float(table[e * heads + head]);
    const int ly0 = t / WS, lx0 = t % WS, ly1 = (t + NT) / WS, lx1 = (t + NT) % WS;
    const int sy0 = wy * WS + ly0, sx0 = wx * WS + lx0, sy1 = wy * WS + ly1, sx1 = wx * WS + lx1;
    const long p0 = (long)((sy0 + shift) % H) * W + (sx0 + shift) % W, p1 = (long)((sy1 + shift) % H) * W + (sx1 + shift) % W;
    const int rq0 = shift > 0 ? region(sy0, H, shift) * 3 + region(sx0, W, shift) : 0;
    const int rq1 = shift > 0 ? region(sy1, H, shift) * 3 + region(sx1, W, shift) : 0;
    float q0[D], q1[D], acc0[D], acc1[D];
    for (int k = 0; k < D; k++) {
        q0[k] = float(img[p0 * 3 * C + head * D + k]) * scale; q1[k] = float(img[p1 * 3 * C + head * D + k]) * scale;
        acc0[k] = 0.0f; acc1[k] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    for (int kb = 0; kb < N; kb += BKQ) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = t; e < BKQ * D; e += NT) {
            const int j = kb + e / D, k = e % D;
            const int jy = wy * WS + j / WS, jx = wx * WS + j % WS;
            const long pj = (long)((jy + shift) % H) * W + (jx + shift) % W;
            Ks[e] = float(img[pj * 3 * C + C + head * D + k]);
            Vs[e] = float(img[pj * 3 * C + 2 * C + head * D + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s0[BKQ], s1[BKQ], mb0 = m0, mb1 = m1;
        for (int jj = 0; jj < BKQ; jj++) {
            const int j = kb + jj, jly = j / WS, jlx = j % WS;
            float d0 = 0.0f, d1 = 0.0f;
            for (int k = 0; k < D; k++) { const float kv = Ks[jj * D + k]; d0 += q0[k] * kv; d1 += q1[k] * kv; }
            d0 += bias[(ly0 - jly + WS - 1) * (2 * WS - 1) + (lx0 - jlx + WS - 1)];
            d1 += bias[(ly1 - jly + WS - 1) * (2 * WS - 1) + (lx1 - jlx + WS - 1)];
            if (shift > 0) {
                const int rk = region(wy * WS + jly, H, shift) * 3 + region(wx * WS + jlx, W, shift);
                if (rk != rq0) d0 -= 100.0f;
                if (rk != rq1) d1 -= 100.0f;
            }
            s0[jj] = d0; s1[jj] = d1; mb0 = max(mb0, d0); mb1 = max(mb1, d1);
        }
        const float c0 = exp(m0 - mb0), c1 = exp(m1 - mb1);
        l0 *= c0; l1 *= c1;
        for (int k = 0; k < D; k++) { acc0[k] *= c0; acc1[k] *= c1; }
        for (int jj = 0; jj < BKQ; jj++) {
            const float e0 = exp(s0[jj] - mb0), e1 = exp(s1[jj] - mb1);
            l0 += e0; l1 += e1;
            for (int k = 0; k < D; k++) { const float vv = Vs[jj * D + k]; acc0[k] += e0 * vv; acc1[k] += e1 * vv; }
        }
        m0 = mb0; m1 = mb1;
    }
    device T* o0 = out + ((long)b * H * W + p0) * C + head * D;
    device T* o1 = out + ((long)b * H * W + p1) * C + head * D;
    for (int k = 0; k < D; k++) { o0[k] = T(acc0[k] / l0); o1[k] = T(acc1[k] / l1); }
#else
    for (int e = t; e < TB; e += N) bias[e] = float(table[e * heads + head]);

    // this thread's query pixel
    const int ly = t / WS, lx = t % WS, sy = wy * WS + ly, sx = wx * WS + lx;
    const long p = (long)((sy + shift) % H) * W + (sx + shift) % W;
    const int rq = shift > 0 ? region(sy, H, shift) * 3 + region(sx, W, shift) : 0;
#ifdef R3
    T q[D];                       // K1.R3: the query kept unscaled in the model's precision (fp16: half the registers)
    float acc[D];
    for (int k = 0; k < D; k++) { q[k] = img[p * 3 * C + head * D + k]; acc[k] = 0.0f; }
#else
    float q[D], acc[D];
    for (int k = 0; k < D; k++) { q[k] = float(img[p * 3 * C + head * D + k]) * scale; acc[k] = 0.0f; }
#endif
    float m = -INFINITY, l = 0.0f;

    for (int kb = 0; kb < N; kb += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = t; e < BK * D; e += N) {
            const int j = kb + e / D, k = e % D;
            const int jy = wy * WS + j / WS, jx = wx * WS + j % WS;
            const long pj = (long)((jy + shift) % H) * W + (jx + shift) % W;
            Ks[e] = float(img[pj * 3 * C + C + head * D + k]);
            Vs[e] = float(img[pj * 3 * C + 2 * C + head * D + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#ifdef R2
        // K1.R2: one key at a time, no score array; the outputs are rescaled only when the row maximum rises
        for (int jj = 0; jj < BK; jj++) {
            const int j = kb + jj, jly = j / WS, jlx = j % WS;
            float d = 0.0f;
            for (int k = 0; k < D; k++) d += float(q[k]) * Ks[jj * D + k];
#ifdef R3
            d *= scale;
#endif
            d += bias[(ly - jly + WS - 1) * (2 * WS - 1) + (lx - jlx + WS - 1)];
            if (shift > 0) {
                const int rk = region(wy * WS + jly, H, shift) * 3 + region(wx * WS + jlx, W, shift);
                if (rk != rq) d -= 100.0f;
            }
            if (d > m) {
                const float c = exp(m - d);
                l *= c;
                for (int k = 0; k < D; k++) acc[k] *= c;
                m = d;
            }
            const float e = exp(d - m);
            l += e;
            for (int k = 0; k < D; k++) acc[k] += e * Vs[jj * D + k];
        }
#else
        float s[BK], mb = m;
        for (int jj = 0; jj < BK; jj++) {
            const int j = kb + jj, jly = j / WS, jlx = j % WS;
            float d = 0.0f;
#ifndef NO_QK
            for (int k = 0; k < D; k++) d += float(q[k]) * Ks[jj * D + k];
#ifdef R3
            d *= scale;
#endif
#else
            d = Ks[jj * D] * float(q[0]);      // keep the loads, drop the dot product
#endif
            d += bias[(ly - jly + WS - 1) * (2 * WS - 1) + (lx - jlx + WS - 1)];
            if (shift > 0) {
                const int rk = region(wy * WS + jly, H, shift) * 3 + region(wx * WS + jlx, W, shift);
                if (rk != rq) d -= 100.0f;
            }
            s[jj] = d; mb = max(mb, d);
        }
#ifdef NO_SOFTMAX
        const float corr = 1.0f; mb = 0.0f;
#else
        const float corr = exp(m - mb);
#endif
        l *= corr;
        for (int k = 0; k < D; k++) acc[k] *= corr;
        for (int jj = 0; jj < BK; jj++) {
#ifdef NO_SOFTMAX
            const float e = s[jj];
#else
            const float e = exp(s[jj] - mb);
#endif
            l += e;
#ifndef NO_PV
            for (int k = 0; k < D; k++) acc[k] += e * Vs[jj * D + k];
#else
            acc[0] += e * Vs[jj * D];
#endif
        }
        m = mb;
#endif
    }
    device T* o = out + ((long)b * H * W + p) * C + head * D;
    for (int k = 0; k < D; k++) o[k] = T(acc[k] / l);
#endif
}

#ifdef R1
#define TGSIZE [[max_total_threads_per_threadgroup(256)]]   // K1.R1: tell the compiler the threadgroup size
#else
#define TGSIZE
#endif
#define WINDOW_KERNEL(NAME, T) \
TGSIZE kernel void NAME(device const T* qkv [[buffer(0)]], device T* out [[buffer(1)]], device const T* table [[buffer(2)]], \
                 constant int& H [[buffer(3)]], constant int& W [[buffer(4)]], constant int& heads [[buffer(5)]], \
                 constant int& shift [[buffer(6)]], constant float& scale [[buffer(7)]], \
                 uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) { \
    threadgroup float Ks[BK * D], Vs[BK * D], bias[TB]; \
    window_attention<T>(qkv, out, table, H, W, heads, shift, scale, g, t, Ks, Vs, bias); \
}
WINDOW_KERNEL(window_attention_float, float)
WINDOW_KERNEL(window_attention_half, half)
'''

# K2: fused category attention. K1's attention core (no position bias, no mask) on groups of 256 pixels in sorted order: each
# pixel is read through the sort indices and its output written straight back to its own place, so the gather, the padding copy,
# the zero-padded heads and the scatter all go. If n is not a multiple of 256, the last group is padded as the official code does,
# with the last rows in reverse order; outputs for those padded rows are not written.
CATEGORY_SRC = r"""
#include <metal_stdlib>
using namespace metal;
constant constexpr int N  = 256;     // pixels per group
constant constexpr int D  = 35;      // channels per head
constant constexpr int BK = 32;      // keys per block in threadgroup memory

inline long sorted_pixel(device const long* idx, int i, int n) {      // position i of the padded sorted order -> pixel
    return idx[i < n ? i : 2 * n - 1 - i];
}

template <typename T>
inline void category_attention(device const T* qkv, device const long* sidx, device T* out, int n, int heads, float scale,
                               uint g, uint t, threadgroup float* Ks, threadgroup float* Vs) {
    const int C = heads * D;
    const int groups = (n + N - 1) / N;
    const int head = g % heads, grp = (g / heads) % groups, b = g / heads / groups;
    device const T* img = qkv + (long)b * n * 3 * C;
    device const long* idx = sidx + (long)b * n;

    const int qi = grp * N + t;
    const long p = sorted_pixel(idx, qi, n);
    float q[D], acc[D];
    for (int k = 0; k < D; k++) { q[k] = float(img[p * 3 * C + head * D + k]) * scale; acc[k] = 0.0f; }
    float m = -INFINITY, l = 0.0f;

    for (int kb = 0; kb < N; kb += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = t; e < BK * D; e += N) {
            const int j = kb + e / D, k = e % D;
            const long pj = sorted_pixel(idx, grp * N + j, n);
            Ks[e] = float(img[pj * 3 * C + C + head * D + k]);
            Vs[e] = float(img[pj * 3 * C + 2 * C + head * D + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s[BK], mb = m;
        for (int jj = 0; jj < BK; jj++) {
            float d = 0.0f;
            for (int k = 0; k < D; k++) d += q[k] * Ks[jj * D + k];
            s[jj] = d; mb = max(mb, d);
        }
        const float corr = exp(m - mb);
        l *= corr;
        for (int k = 0; k < D; k++) acc[k] *= corr;
        for (int jj = 0; jj < BK; jj++) {
            const float e = exp(s[jj] - mb);
            l += e;
            for (int k = 0; k < D; k++) acc[k] += e * Vs[jj * D + k];
        }
        m = mb;
    }
    if (qi < n) {
        device T* o = out + ((long)b * n + p) * C + head * D;
        for (int k = 0; k < D; k++) o[k] = T(acc[k] / l);
    }
}

#define CATEGORY_KERNEL(NAME, T) \
[[max_total_threads_per_threadgroup(256)]] kernel void NAME(device const T* qkv [[buffer(0)]], device const long* idx [[buffer(1)]], \
                 device T* out [[buffer(2)]], constant int& n [[buffer(3)]], constant int& heads [[buffer(4)]], \
                 constant float& scale [[buffer(5)]], \
                 uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) { \
    threadgroup float Ks[BK * D], Vs[BK * D]; \
    category_attention<T>(qkv, idx, out, n, heads, scale, g, t, Ks, Vs); \
}
CATEGORY_KERNEL(category_attention_float, float)
CATEGORY_KERNEL(category_attention_half, half)
"""


def category_attention(qkv, sort_idx, heads, scale, defines=()):
    """K2: category attention on qkv (b, n, 3 * heads * 35), with sort_idx (b, n) from torch.sort of the category ids.
    Returns (b, n, heads * 35) in the original pixel order, as the official AC_MSA before its proj."""
    b, n, c3 = qkv.shape
    c = c3 // 3
    assert c == heads * 35 and n >= 256
    qkv = qkv.contiguous()
    idx = sort_idx.to(torch.int64).contiguous()
    out = torch.empty(b, n, c, dtype=qkv.dtype, device=qkv.device)
    lib = compiled(CATEGORY_SRC, defines)
    kern = lib.category_attention_half if qkv.dtype == torch.float16 else lib.category_attention_float
    groups = b * ((n + 255) // 256) * heads
    kern(qkv, idx, out, n, heads, float(scale), threads=groups * 256, group_size=256)
    return out


# K3: fused dictionary attention scores. For each pixel: normalise its query, score it against the 128 normalised, per-token
# scaled keys, softmax, and the argmax (its category). One pass writes the weights and the category ids; the official code makes
# separate passes for the normalise, the score matrix, the scaling, the softmax and (in AC_MSA) the argmax.
# 4 threads per pixel, each with 32 of the tokens (t = lane % 4 + 4 i); the quad combines its max, sum and argmax by shuffles.
DICT_SRC = r"""
#include <metal_stdlib>
using namespace metal;
constant constexpr int M  = 128;     // tokens
constant constexpr int RC = 20;      // query and key channels
constant constexpr int TPT = M / 4;  // tokens per thread
constant constexpr int PPG = 64;     // pixels per threadgroup (256 threads)

template <typename T>
inline void dict_scores(device const T* q, device const float* kf, device T* sim, device long* ids, int n,
                        uint g, uint t, uint lane, threadgroup float* K) {
    for (int e = t; e < M * RC; e += 256) K[e] = kf[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long p = (long)g * PPG + t / 4;           // pixel (over batch x n)
    const int sub = t % 4;
    if (p >= n) return;
    float qv[RC], nn = 0.0f;
    for (int k = 0; k < RC; k++) { qv[k] = float(q[p * RC + k]); nn += qv[k] * qv[k]; }
    const float inv = 1.0f / max(sqrt(nn), 1e-12f);   // F.normalize
    float s[TPT], mx = -INFINITY;
    for (int i = 0; i < TPT; i++) {
        const int tk = sub + 4 * i;
        float d = 0.0f;
        for (int k = 0; k < RC; k++) d += qv[k] * K[tk * RC + k];
        s[i] = d * inv; mx = max(mx, s[i]);
    }
    mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
    float sum = 0.0f;
    for (int i = 0; i < TPT; i++) { s[i] = exp(s[i] - mx); sum += s[i]; }
    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2);
    const float r = 1.0f / sum;
    // argmax on the stored (rounded) weights, first index on ties, as torch.argmax on sim
    float best = -1.0f; int bi = 0;
    device T* o = sim + p * M;
    for (int i = 0; i < TPT; i++) {
        const T w = T(s[i] * r);
        o[sub + 4 * i] = w;
        if (float(w) > best) { best = float(w); bi = sub + 4 * i; }
    }
    for (int x = 1; x <= 2; x <<= 1) {
        const float ob = simd_shuffle_xor(best, x); const int oi = simd_shuffle_xor(bi, x);
        if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
    }
    if (sub == 0) ids[p] = bi;
}

#define DICT_KERNEL(NAME, T) \
[[max_total_threads_per_threadgroup(256)]] kernel void NAME(device const T* q [[buffer(0)]], device const float* kf [[buffer(1)]], \
                 device T* sim [[buffer(2)]], device long* ids [[buffer(3)]], constant int& n [[buffer(4)]], \
                 uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float K[M * RC]; \
    dict_scores<T>(q, kf, sim, ids, n, g, t, lane, K); \
}
DICT_KERNEL(dict_scores_float, float)
DICT_KERNEL(dict_scores_half, half)
"""


def dictionary_scores(q, kf, defines=()):
    """K3: q (b, n, 20) the pixel queries (wq(x)); kf (b, 128, 20) the keys, normalised and multiplied by each token's scale
    1 + clamp(scale, 0, 1) * log(128). Returns sim (b, n, 128), the softmax weights, and ids (b, n), their argmax."""
    b, n, rc = q.shape
    m = kf.shape[1]
    assert rc == 20 and m == 128
    q = q.contiguous()
    sim = torch.empty(b, n, m, dtype=q.dtype, device=q.device)
    ids = torch.empty(b, n, dtype=torch.int64, device=q.device)
    lib = compiled(DICT_SRC, defines)
    kern = lib.dict_scores_half if q.dtype == torch.float16 else lib.dict_scores_float
    for i in range(b):   # the keys differ per image (the dictionary is refined per image)
        kern(q[i], kf[i].float().contiguous(), sim[i], ids[i], n, threads=(n + 63) // 64 * 256, group_size=256)
    return sim, ids


# K4: the FFN's middle, fused (docs/performance/optimizations.md, section K4). The official ConvFFN computes, on the
# 420-channel hidden image h0 = fc1(x):  h = gelu(h0);  h = h + gelu(depthwise_conv5x5(h) + bias);  then fc2(h).
# PyTorch runs that as four passes over the hidden image (GELU, convolution, GELU, add), each reading and writing it.
# One threadgroup here takes one channel of a block 16 pixels wide and 128 tall: it applies the first GELU while copying
# the block and its 2-pixel border into threadgroup memory (zeros outside the image, as the convolution's padding), then
# each thread computes 8 pixels down a column, sliding the 5 x 5 window in registers: the 25-tap convolution, bias,
# second GELU and the residual add, each pixel written once. (K4.V0, one pixel per thread, was slower than PyTorch.)
FFN_SRC = r"""
#include <metal_stdlib>
using namespace metal;
#ifndef RPT
#define RPT 8                            // output rows per thread (the 5 x 5 window slides down in registers)
#endif
constant constexpr int TX = 16;          // block width
constant constexpr int TY = 16 * RPT;    // block height
constant constexpr int R  = 2;           // convolution radius (5 x 5)
constant constexpr int SX = TX + 2 * R, SY = TY + 2 * R;   // staged block

#ifdef FASTEXP
#define EXP exp
#define DIV(a, b) ((a) / (b))
#else
#define EXP precise::exp
#define DIV(a, b) precise::divide(a, b)
#endif
// erf (Metal has none): near zero its Taylor series (terms up to x^13; the first left out is below 1e-9 for |x| < 0.5),
// elsewhere 1 - erfc with the Chebyshev fit of Numerical Recipes (fractional error of erfc below 1.2e-7).
inline float erf_(float x) {
    const float z = fabs(x);
    if (z < 0.5f) {
        const float x2 = x * x;
        return 1.1283791670955126f * x * (1.0f + x2 * (-1.0f / 3 + x2 * (1.0f / 10 + x2 * (-1.0f / 42 + x2 * (1.0f / 216 +
               x2 * (-1.0f / 1320 + x2 * (1.0f / 9360)))))));
    }
    const float t = DIV(1.0f, 1.0f + 0.5f * z);
    const float r = t * EXP(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
                    t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
                    t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - r : r - 1.0f;
}
inline float gelu(float x) { return 0.5f * x * (1.0f + erf_(x * 0.70710678118654752f)); }   // nn.GELU(), exact form

template <typename T>
inline void ffn_mid(device const T* h0, device T* out, device const float* wt, device const float* bias, int H, int W,
                    uint g, uint t, threadgroup float* S) {
    const int tx = (W + TX - 1) / TX, ty = (H + TY - 1) / TY;
    const int c = g / (tx * ty), blk = g % (tx * ty);
    const int y0 = (blk / tx) * TY, x0 = (blk % tx) * TX;
    device const T* src = h0 + (long)c * H * W;
    for (int e = t; e < SX * SY; e += 256) {              // stage gelu(h0) for the block and its border
        const int y = y0 + e / SX - R, x = x0 + e % SX - R;
        S[e] = (y >= 0 && y < H && x >= 0 && x < W) ? gelu(float(src[y * W + x])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int lx = t % TX, ly = (t / TX) * RPT, x = x0 + lx;
    if (x >= W) return;
    float k[25];
    for (int i = 0; i < 25; i++) k[i] = wt[c * 25 + i];
    const float b = bias[c];
    float win[5][5];                                       // rows ly .. ly+4 of the staged block, columns lx .. lx+4
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 5; j++) win[i + 1][j] = S[(ly + i) * SX + lx + j];
    for (int r = 0; r < RPT; r++) {
        const int y = y0 + ly + r;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 5; j++) win[i][j] = win[i + 1][j];
        for (int j = 0; j < 5; j++) win[4][j] = S[(ly + r + 4) * SX + lx + j];
        if (y >= H) break;
        float acc = 0.0f;                                  // the taps first, then the bias (as PyTorch): less rounding
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++) acc += k[i * 5 + j] * win[i][j];
        out[(long)c * H * W + y * W + x] = T(win[2][2] + gelu(acc + b));
    }
}

#define FFN_KERNEL(NAME, T) \
[[max_total_threads_per_threadgroup(256)]] kernel void NAME(device const T* h0 [[buffer(0)]], device T* out [[buffer(1)]], \
                 device const float* wt [[buffer(2)]], device const float* bias [[buffer(3)]], constant int& H [[buffer(4)]], \
                 constant int& W [[buffer(5)]], uint g [[threadgroup_position_in_grid]], \
                 uint t [[thread_position_in_threadgroup]]) { \
    threadgroup float S[SX * SY]; \
    ffn_mid<T>(h0, out, wt, bias, H, W, g, t, S); \
}
FFN_KERNEL(ffn_mid_float, float)
FFN_KERNEL(ffn_mid_half, half)
"""


def ffn_mid(h0, h, w, weight, bias, defines=()):
    """K4: h0 (channels, h*w), fc1's output for one image, channels first. Returns gelu(h0) + gelu(dwconv5x5(gelu(h0)) + bias),
    same shape and precision: what ConvFFN feeds fc2. weight (channels, 1, 5, 5), bias (channels,)."""
    c, n = h0.shape
    assert n == h * w and tuple(weight.shape) == (c, 1, 5, 5)
    h0 = h0.contiguous()
    out = torch.empty_like(h0)
    lib = compiled(FFN_SRC, defines)
    kern = lib.ffn_mid_half if h0.dtype == torch.float16 else lib.ffn_mid_float
    rpt = next((int(d.split()[1]) for d in defines if d.startswith('RPT ')), 8)
    groups = c * ((h + 16 * rpt - 1) // (16 * rpt)) * ((w + 15) // 16)
    dev = h0.device
    kern(h0, out, weight.to(dev, torch.float32).reshape(c, 25).contiguous(), bias.to(dev, torch.float32).contiguous(), h, w,
         threads=groups * 256, group_size=256)
    return out


# K1.Qn: K1 rewritten so each thread handles QPT queries, using every key and value it reads QPT times.
WINDOW_Q_SRC = r'''
#include <metal_stdlib>
using namespace metal;

#ifndef QPT
#define QPT 1                        // K1.Qn: queries per thread (each key and value read is used QPT times)
#endif
#ifndef BKEYS
#define BKEYS 32
#endif
constant constexpr int WS = 16;      // window side
constant constexpr int N  = 256;     // pixels per window
constant constexpr int D  = 35;      // channels per head
constant constexpr int BK = BKEYS;   // keys per block in threadgroup memory
constant constexpr int NT = N / QPT; // threads per threadgroup
constant constexpr int TB = (2 * WS - 1) * (2 * WS - 1);   // position-bias table rows: 961

inline int region(int s, int size, int shift) {            // calculate_mask's three slices along one axis
    return s < size - WS ? 0 : (s < size - shift ? 1 : 2);
}

template <typename T>
inline void window_attention(device const T* qkv, device T* out, device const T* table,
                             int H, int W, int heads, int shift, float scale,
                             uint g, uint t, threadgroup float* Ks, threadgroup float* Vs, threadgroup float* bias) {
    const int C = heads * D, nwx = W / WS, nw = nwx * (H / WS);
    const int head = g % heads, win = (g / heads) % nw, b = g / (heads * nw);
    const int wy = win / nwx, wx = win % nwx;
    device const T* img = qkv + (long)b * H * W * 3 * C;

    for (int e = t; e < TB; e += NT) bias[e] = float(table[e * heads + head]);

    // this thread's query pixels: t, t + NT, ...
    int ly[QPT], lx[QPT], rq[QPT];
    long p[QPT];
    float q[QPT][D], acc[QPT][D], m[QPT], l[QPT];
    for (int a = 0; a < QPT; a++) {
        const int qi = t + a * NT;
        ly[a] = qi / WS; lx[a] = qi % WS;
        const int sy = wy * WS + ly[a], sx = wx * WS + lx[a];
        p[a] = (long)((sy + shift) % H) * W + (sx + shift) % W;
        rq[a] = shift > 0 ? region(sy, H, shift) * 3 + region(sx, W, shift) : 0;
        for (int k = 0; k < D; k++) { q[a][k] = float(img[p[a] * 3 * C + head * D + k]) * scale; acc[a][k] = 0.0f; }
        m[a] = -INFINITY; l[a] = 0.0f;
    }

    for (int kb = 0; kb < N; kb += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = t; e < BK * D; e += NT) {
            const int j = kb + e / D, k = e % D;
            const int jy = wy * WS + j / WS, jx = wx * WS + j % WS;
            const long pj = (long)((jy + shift) % H) * W + (jx + shift) % W;
            Ks[e] = float(img[pj * 3 * C + C + head * D + k]);
            Vs[e] = float(img[pj * 3 * C + 2 * C + head * D + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s[QPT][BK], mb[QPT];
        for (int a = 0; a < QPT; a++) mb[a] = m[a];
        for (int jj = 0; jj < BK; jj++) {
            const int j = kb + jj, jly = j / WS, jlx = j % WS;
            float d[QPT];
            for (int a = 0; a < QPT; a++) d[a] = 0.0f;
#ifndef NO_QK
            for (int k = 0; k < D; k++) {
                const float kv = Ks[jj * D + k];             // one read, used by all QPT queries
                for (int a = 0; a < QPT; a++) d[a] += q[a][k] * kv;
            }
#else
            for (int a = 0; a < QPT; a++) d[a] = Ks[jj * D] * q[a][0];
#endif
            const int rk = shift > 0 ? region(wy * WS + jly, H, shift) * 3 + region(wx * WS + jlx, W, shift) : 0;
            for (int a = 0; a < QPT; a++) {
                float x = d[a] + bias[(ly[a] - jly + WS - 1) * (2 * WS - 1) + (lx[a] - jlx + WS - 1)];
                if (shift > 0 && rk != rq[a]) x -= 100.0f;
                s[a][jj] = x; mb[a] = max(mb[a], x);
            }
        }
        for (int a = 0; a < QPT; a++) {
#ifdef NO_SOFTMAX
            const float corr = 1.0f; mb[a] = 0.0f;
#else
            const float corr = exp(m[a] - mb[a]);
#endif
            l[a] *= corr;
            for (int k = 0; k < D; k++) acc[a][k] *= corr;
            for (int jj = 0; jj < BK; jj++) {
#ifdef NO_SOFTMAX
                s[a][jj] = s[a][jj];
#else
                s[a][jj] = exp(s[a][jj] - mb[a]);
#endif
                l[a] += s[a][jj];
            }
            m[a] = mb[a];
        }
        for (int jj = 0; jj < BK; jj++) {
#ifndef NO_PV
            for (int k = 0; k < D; k++) {
                const float vv = Vs[jj * D + k];             // one read, used by all QPT queries
                for (int a = 0; a < QPT; a++) acc[a][k] += s[a][jj] * vv;
            }
#else
            for (int a = 0; a < QPT; a++) acc[a][0] += s[a][jj] * Vs[jj * D];
#endif
        }
    }
    for (int a = 0; a < QPT; a++) {
        device T* o = out + ((long)b * H * W + p[a]) * C + head * D;
        for (int k = 0; k < D; k++) o[k] = T(acc[a][k] / l[a]);
    }
}

#define WINDOW_KERNEL(NAME, T) \
kernel void NAME(device const T* qkv [[buffer(0)]], device T* out [[buffer(1)]], device const T* table [[buffer(2)]], \
                 constant int& H [[buffer(3)]], constant int& W [[buffer(4)]], constant int& heads [[buffer(5)]], \
                 constant int& shift [[buffer(6)]], constant float& scale [[buffer(7)]], \
                 uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) { \
    threadgroup float Ks[BK * D], Vs[BK * D], bias[TB]; \
    window_attention<T>(qkv, out, table, H, W, heads, shift, scale, g, t, Ks, Vs, bias); \
}
WINDOW_KERNEL(window_attention_float, float)
WINDOW_KERNEL(window_attention_half, half)
'''

_lib = None
_libs = {}


def compiled(src, defines=()):
    """Compile a kernel source once per set of #defines (the defines switch parts off for diagnostics only)."""
    key = (src, tuple(defines))
    if key not in _libs:
        _libs[key] = torch.mps.compile_shader(''.join(f'#define {d}\n' for d in defines) + src)
    return _libs[key]


def window_attention(qkv, h, w, heads, shift, scale, table, defines=()):
    """qkv: (b, h*w, 3*heads*35), pixels in image order. Returns the attention output (b, h*w, heads*35), in image order,
    before the output projection. table: the layer's (961, heads) position-bias table."""
    global _lib
    _lib = compiled(WINDOW_Q_SRC if any(d.startswith('QPT') for d in defines) else WINDOW_SRC, defines)
    b, n, c3 = qkv.shape
    assert n == h * w and h % 16 == 0 and w % 16 == 0 and c3 == 3 * heads * 35
    qkv = qkv.contiguous()
    out = torch.empty(b, n, c3 // 3, dtype=qkv.dtype, device=qkv.device)
    kern = _lib.window_attention_half if qkv.dtype == torch.float16 else _lib.window_attention_float
    groups = b * (h // 16) * (w // 16) * heads
    qpt = 2 if 'Q2H' in defines else next((int(d.split()[1]) for d in defines if d.startswith('QPT ')), 1)
    nt = 256 // qpt
    kern(qkv, out, table.to(qkv.device, qkv.dtype).contiguous(), h, w, heads, shift, float(scale), threads=groups * nt, group_size=nt)
    return out


WINDOW_MMA_SRC = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(M4)
#define RT 1      // M4: 8 queries per SIMD group (1 row tile), 32 SIMD groups, 1024 threads
#elif defined(M3)
#define RT 2      // M3: 16 queries per SIMD group (2 row tiles), 16 SIMD groups, 512 threads
#else
#define RT 4      // 32 queries per SIMD group (4 row tiles), 8 SIMD groups, 256 threads
#endif
constant constexpr int WS = 16, N = 256, D = 35, DP = 40, BK = 16, TB = (2 * WS - 1) * (2 * WS - 1);
constant constexpr int ROWS = RT * 8, NT = N / ROWS * 32;   // queries per SIMD group, threads per threadgroup

inline int region(int s, int size, int shift) { return s < size - WS ? 0 : (s < size - shift ? 1 : 2); }

template <typename T>
inline void window_attention_mma(device const T* qkv, device T* out, device const T* table,
                                 int H, int W, int heads, int shift, float scale, uint g, uint t, ushort sg, ushort lane,
                                 threadgroup float* Ks, threadgroup float* Vs, threadgroup float* bias,
                                 threadgroup float* scratch, threadgroup float* corr_all) {
    const int C = heads * D, nwx = W / WS, nw = nwx * (H / WS);
    const int head = g % heads, win = (g / heads) % nw, b = g / (heads * nw);
    const int wy = win / nwx, wx = win % nwx;
    device const T* img = qkv + (long)b * H * W * 3 * C;
    threadgroup float* sc = scratch + sg * ROWS * BK;    // this SIMD group's ROWS x 16 scratch
    threadgroup float* cr = corr_all + sg * ROWS;
    const bool rl = lane < ROWS;                          // lanes that own a query row

    for (int e = t; e < TB; e += NT) bias[e] = float(table[e * heads + head]);

    // this lane's query row
    const int qi = sg * ROWS + lane % ROWS, ly = qi / WS, lx = qi % WS, sy = wy * WS + ly, sx = wx * WS + lx;
    const long p = (long)((sy + shift) % H) * W + (sx + shift) % W;
    const int rq = shift > 0 ? region(sy, H, shift) * 3 + region(sx, W, shift) : 0;
    const short qid = lane / 4, er = (qid & 4) + (lane / 2) % 4;   // the row of each 8 x 8 tile this lane holds

    simdgroup_float8x8 Q[RT][5], O[RT][5];
    for (int c = 0; c < 5; c++) {
        for (int k = 0; k < 8; k++) {
            const int ch = c * 8 + k;
            if (rl) sc[lane * 8 + k] = ch < D ? float(img[p * 3 * C + head * D + ch]) * scale : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int rt = 0; rt < RT; rt++) {
            simdgroup_load(Q[rt][c], sc + rt * 64, 8);
            O[rt][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m = -INFINITY, l = 0.0f;

    for (int kb = 0; kb < N; kb += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = t; e < BK * DP; e += NT) {
            const int j = kb + e / DP, k = e % DP;
            float kv = 0.0f, vv = 0.0f;
            if (k < D) {
                const int jy = wy * WS + j / WS, jx = wx * WS + j % WS;
                const long pj = (long)((jy + shift) % H) * W + (jx + shift) % W;
                kv = float(img[pj * 3 * C + C + head * D + k]);
                vv = float(img[pj * 3 * C + 2 * C + head * D + k]);
            }
#ifdef M2
            Ks[k * BK + (e / DP)] = kv; Vs[e] = vv;          // M2: keys stored transposed, channels x keys
#else
            Ks[e] = kv; Vs[e] = vv;
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // scores for ROWS queries x 16 keys
        for (int rt = 0; rt < RT; rt++)
            for (int kt = 0; kt < 2; kt++) {
                simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), B;
#ifndef NO_QK
                for (int c = 0; c < 5; c++) {
#ifdef M2
                    simdgroup_load(B, Ks + c * 8 * BK + kt * 8, BK);
#else
                    simdgroup_load(B, Ks + kt * 8 * DP + c * 8, DP, ulong2(0, 0), true);
#endif
                    simdgroup_multiply_accumulate(S, Q[rt][c], B, S);
                }
#endif
                simdgroup_store(S, sc + rt * 8 * BK + kt * 8, BK);
            }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // softmax of this lane's row: bias, mask, online max and sum
#ifndef NO_SOFTMAX
        float sv[BK], mb = m;
        for (int jj = 0; jj < BK; jj++) {
            const int j = kb + jj, jly = j / WS, jlx = j % WS;
            float d = sc[(lane % ROWS) * BK + jj] + bias[(ly - jly + WS - 1) * (2 * WS - 1) + (lx - jlx + WS - 1)];
            if (shift > 0 && region(wy * WS + jly, H, shift) * 3 + region(wx * WS + jlx, W, shift) != rq) d -= 100.0f;
            sv[jj] = d; mb = max(mb, d);
        }
        const float corr = exp(m - mb);
        l *= corr;
        for (int jj = 0; jj < BK; jj++) { const float e = exp(sv[jj] - mb); l += e; if (rl) sc[lane * BK + jj] = e; }
        m = mb; if (rl) cr[lane] = corr;
#else
        l = 1.0f; if (rl) cr[lane] = 1.0f;
#endif
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(corr) O + P V
        for (int rt = 0; rt < RT; rt++) {
            const float f = cr[rt * 8 + er];
            for (int c = 0; c < 5; c++) { O[rt][c].thread_elements()[0] *= f; O[rt][c].thread_elements()[1] *= f; }
        }
        for (int rt = 0; rt < RT; rt++)
            for (int kt = 0; kt < 2; kt++) {
                simdgroup_float8x8 A, B;
                simdgroup_load(A, sc + rt * 8 * BK + kt * 8, BK);
#ifndef NO_PV
                for (int c = 0; c < 5; c++) {
                    simdgroup_load(B, Vs + kt * 8 * DP + c * 8, DP);
                    simdgroup_multiply_accumulate(O[rt][c], A, B, O[rt][c]);
                }
#endif
            }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // divide by the sum and write each lane's row to its pixel
    if (rl) cr[lane] = 1.0f / l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device T* o = out + ((long)b * H * W + p) * C + head * D;
    for (int c = 0; c < 5; c++) {
        for (int rt = 0; rt < RT; rt++) {
            const float f = cr[rt * 8 + er];
            O[rt][c].thread_elements()[0] *= f; O[rt][c].thread_elements()[1] *= f;
            simdgroup_store(O[rt][c], sc + rt * 64, 8);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rl) for (int k = 0; k < 8; k++) if (c * 8 + k < D) o[c * 8 + k] = T(sc[lane * 8 + k]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define WINDOW_MMA_KERNEL(NAME, T) \
kernel void NAME(device const T* qkv [[buffer(0)]], device T* out [[buffer(1)]], device const T* table [[buffer(2)]], \
                 constant int& H [[buffer(3)]], constant int& W [[buffer(4)]], constant int& heads [[buffer(5)]], \
                 constant int& shift [[buffer(6)]], constant float& scale [[buffer(7)]], \
                 uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]], \
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float Ks[BK * DP], Vs[BK * DP], bias[TB], scratch[N * BK], corr[N]; \
    window_attention_mma<T>(qkv, out, table, H, W, heads, shift, scale, g, t, sg, lane, Ks, Vs, bias, scratch, corr); \
}
WINDOW_MMA_KERNEL(window_attention_mma_float, float)
WINDOW_MMA_KERNEL(window_attention_mma_half, half)
"""

_lib_mma = None


def window_attention_mma(qkv, h, w, heads, shift, scale, table, defines=()):
    """K1.M1: as window_attention, with the matrix multiplies on 8 x 8 SIMD-group matrix instructions."""
    global _lib_mma
    _lib_mma = compiled(WINDOW_MMA5_SRC if 'M5' in defines else WINDOW_MMA_SRC, [d for d in defines if d != 'M5'])
    b, n, c3 = qkv.shape
    assert n == h * w and h % 16 == 0 and w % 16 == 0 and c3 == 3 * heads * 35
    qkv = qkv.contiguous()
    out = torch.empty(b, n, c3 // 3, dtype=qkv.dtype, device=qkv.device)
    kern = _lib_mma.window_attention_mma_half if qkv.dtype == torch.float16 else _lib_mma.window_attention_mma_float
    groups = b * (h // 16) * (w // 16) * heads
    nt = 1024 if 'M4' in defines else 512 if ('M3' in defines or 'M5' in defines) else 256
    kern(qkv, out, table.to(qkv.device, qkv.dtype).contiguous(), h, w, heads, shift, float(scale), threads=groups * nt, group_size=nt)
    return out


# K1.M5: K1.M3's layout (16 queries per SIMD group, keys stored transposed) with the softmax done in registers on the score tiles
# (MLX's attention-kernel layout: in an 8 x 8 tile, lane l holds row (l/4 & 4) + (l/2) % 4, columns (l/4 & 2) * 2 + (l % 2) * 2 and
# the next one; the 4 lanes that share a row differ in lane bits 0 and 3, so a row's max and sum are two shuffles). The scores
# become the weights in place and feed P V directly; the output goes from registers to memory. No scratch round trip.
WINDOW_MMA5_SRC = r"""
#ifdef M6
#pragma METAL fp math_mode(fast)   // M6: fast math (PyTorch compiles without it); no infinities allowed
#define MINF (-1e30f)
#else
#define MINF (-INFINITY)
#endif
#ifdef M7
#define TIN(T) T          // M7: matrix inputs in the model's precision (fp16 in the fp16 model); accumulators stay fp32
#else
#define TIN(T) float
#endif
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr int WS = 16, N = 256, D = 35, DP = 40, BK = 16, TB = (2 * WS - 1) * (2 * WS - 1);
constant constexpr int RT = 2, ROWS = RT * 8, NT = N / ROWS * 32;

inline int region(int s, int size, int shift) { return s < size - WS ? 0 : (s < size - shift ? 1 : 2); }
inline float rowmax(float v) { v = max(v, simd_shuffle_xor(v, 1)); return max(v, simd_shuffle_xor(v, 8)); }
inline float rowsum(float v) { v += simd_shuffle_xor(v, 1); return v + simd_shuffle_xor(v, 8); }

template <typename T, typename TI>     // TI: the matrix inputs' type, float, or T itself in M7
inline void win5(device const T* qkv, device T* out, device const T* table, int H, int W, int heads, int shift, float scale,
                 uint g, uint t, ushort sg, ushort lane, threadgroup TI* Kt, threadgroup TI* Vs, threadgroup float* bias,
                 threadgroup TI* scratch) {
    const int C = heads * D, nwx = W / WS, nw = nwx * (H / WS);
    const int head = g % heads, win = (g / heads) % nw, b = g / (heads * nw);
    const int wy = win / nwx, wx = win % nwx;
    device const T* img = qkv + (long)b * H * W * 3 * C;
    threadgroup TI* sc = scratch + sg * ROWS * 8;
    for (int e = t; e < TB; e += NT) bias[e] = float(table[e * heads + head]);

    const short qid = lane / 4, er = (qid & 4) + (lane / 2) % 4, ec = (qid & 2) * 2 + (lane % 2) * 2;
    // the query row this lane holds in each row tile
    int qy[RT], qx[RT], rq[RT];
    long qp[RT];
    for (int rt = 0; rt < RT; rt++) {
        const int qi = sg * ROWS + rt * 8 + er, sy = wy * WS + qi / WS, sx = wx * WS + qi % WS;
        qy[rt] = qi / WS; qx[rt] = qi % WS;
        qp[rt] = (long)((sy + shift) % H) * W + (sx + shift) % W;
        rq[rt] = shift > 0 ? region(sy, H, shift) * 3 + region(sx, W, shift) : 0;
    }

    // Q through scratch, once: lanes 0..15 each load one query row, 8 channels at a time
    simdgroup_matrix<TI, 8, 8> Q[RT][5];
    simdgroup_float8x8 O[RT][5];
    {
        const int qi = sg * ROWS + lane % ROWS, sy = wy * WS + qi / WS, sx = wx * WS + qi % WS;
        const long p = (long)((sy + shift) % H) * W + (sx + shift) % W;
        for (int c = 0; c < 5; c++) {
            if (lane < ROWS) for (int k = 0; k < 8; k++) {
                const int ch = c * 8 + k;
                sc[lane * 8 + k] = TI(ch < D ? float(img[p * 3 * C + head * D + ch]) * scale : 0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int rt = 0; rt < RT; rt++) { simdgroup_load(Q[rt][c], sc + rt * 64, 8); O[rt][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    float m[RT], l[RT];
    for (int rt = 0; rt < RT; rt++) { m[rt] = MINF; l[rt] = 0.0f; }

    for (int kb = 0; kb < N; kb += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = t; e < BK * DP; e += NT) {
            const int j = kb + e / DP, k = e % DP;
            float kv = 0.0f, vv = 0.0f;
            if (k < D) {
                const int jy = wy * WS + j / WS, jx = wx * WS + j % WS;
                const long pj = (long)((jy + shift) % H) * W + (jx + shift) % W;
                kv = float(img[pj * 3 * C + C + head * D + k]);
                vv = float(img[pj * 3 * C + 2 * C + head * D + k]);
            }
            Kt[k * BK + e / DP] = TI(kv); Vs[e] = TI(vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int rt = 0; rt < RT; rt++) {
            simdgroup_float8x8 S[2];
            simdgroup_matrix<TI, 8, 8> P[2];
            for (int kt = 0; kt < 2; kt++) {
                simdgroup_matrix<TI, 8, 8> B;
                S[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int c = 0; c < 5; c++) {
                    simdgroup_load(B, Kt + c * 8 * BK + kt * 8, BK);
                    simdgroup_multiply_accumulate(S[kt], Q[rt][c], B, S[kt]);
                }
            }
            // bias, mask and the online softmax, on this lane's 4 elements of the row
            float v[4], mb = m[rt];
            for (int kt = 0; kt < 2; kt++)
                for (int i = 0; i < 2; i++) {
                    const int j = kb + kt * 8 + ec + i, jy = j / WS, jx = j % WS;
                    float d = S[kt].thread_elements()[i] + bias[(qy[rt] - jy + WS - 1) * (2 * WS - 1) + (qx[rt] - jx + WS - 1)];
                    if (shift > 0 && region(wy * WS + jy, H, shift) * 3 + region(wx * WS + jx, W, shift) != rq[rt]) d -= 100.0f;
                    v[kt * 2 + i] = d; mb = max(mb, d);
                }
            mb = rowmax(mb);
            const float corr = exp(m[rt] - mb);
            float ps = 0.0f;
            for (int kt = 0; kt < 2; kt++)
                for (int i = 0; i < 2; i++) { const float e = exp(v[kt * 2 + i] - mb); ps += e; P[kt].thread_elements()[i] = TI(e); }
            l[rt] = l[rt] * corr + rowsum(ps);
            m[rt] = mb;
            for (int c = 0; c < 5; c++) {
                O[rt][c].thread_elements()[0] *= corr; O[rt][c].thread_elements()[1] *= corr;
                for (int kt = 0; kt < 2; kt++) {
                    simdgroup_matrix<TI, 8, 8> B;
                    simdgroup_load(B, Vs + kt * 8 * DP + c * 8, DP);
                    simdgroup_multiply_accumulate(O[rt][c], P[kt], B, O[rt][c]);
                }
            }
        }
    }
    // straight from registers to the output
    for (int rt = 0; rt < RT; rt++) {
        device T* o = out + ((long)b * H * W + qp[rt]) * C + head * D;
        const float f = 1.0f / l[rt];
        for (int c = 0; c < 5; c++)
            for (int i = 0; i < 2; i++) {
                const int ch = c * 8 + ec + i;
                if (ch < D) o[ch] = T(O[rt][c].thread_elements()[i] * f);
            }
    }
}

#define WIN5_KERNEL(NAME, T) \
kernel void NAME(device const T* qkv [[buffer(0)]], device T* out [[buffer(1)]], device const T* table [[buffer(2)]], \
                 constant int& H [[buffer(3)]], constant int& W [[buffer(4)]], constant int& heads [[buffer(5)]], \
                 constant int& shift [[buffer(6)]], constant float& scale [[buffer(7)]], \
                 uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]], \
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup TIN(T) Kt[DP * BK], Vs[BK * DP], scratch[N * 8]; threadgroup float bias[TB]; \
    win5<T, TIN(T)>(qkv, out, table, H, W, heads, shift, scale, g, t, sg, lane, Kt, Vs, bias, scratch); \
}
WIN5_KERNEL(window_attention_mma_float, float)
WIN5_KERNEL(window_attention_mma_half, half)
"""


# Versions of K1.M: each is WINDOW_MMA_SRC compiled with these #defines (docs/performance/optimizations.md, section K1.M).
# K1.Qn: K1 with n queries per thread, and the key block size that goes with it.
# K4.Vn: versions of K4 (docs/performance/optimizations.md, section K4).
K4_VERSIONS = {'K4.V0': ('RPT 1',), 'K4.V1': ('RPT 2',), 'K4.V2': ('RPT 4',), 'K4.V3': ('RPT 8',), 'K4.V4': ('FASTEXP',), 'K4.V5': ('RPT 4', 'FASTEXP'),
               'K4.V6': ('RPT 16',), 'K4.V7': ('RPT 7',), 'K4.V8': ('RPT 14',)}
# K1.Rn: K1 with less register use (docs/performance/k1-window-attention.md).
K1R_VERSIONS = {'K1.R1': ('R1',), 'K1.R2': ('R2',), 'K1.R3': ('R3',), 'K1.R4': ('R1', 'R2', 'R3'), 'K1.R5': ('R1', 'R3')}

K1Q_VERSIONS = {'K1.Q1': ('QPT 1', 'BKEYS 32'), 'K1.Q2': ('QPT 2', 'BKEYS 16'), 'K1.Q2b8': ('QPT 2', 'BKEYS 8'), 'K1.Q4': ('QPT 4', 'BKEYS 8'), 'K1.Q4b4': ('QPT 4', 'BKEYS 4'),
                'K1.Q2h': ('Q2H', 'BKQ 16'), 'K1.Q2h32': ('Q2H', 'BKQ 32'), 'K1.Q2h8': ('Q2H', 'BKQ 8')}

K1M_VERSIONS = {'K1.M1': (), 'K1.M2': ('M2',), 'K1.M3': ('M2', 'M3'), 'K1.M4': ('M2', 'M4'), 'K1.M5': ('M5',), 'K1.M6': ('M5', 'M6'), 'K1.M7': ('M5', 'M7')}


def BENCH_VARIANTS(qkv, args):
    out = {name: (lambda d=d: window_attention_mma(qkv, *args, defines=d)) for name, d in K1M_VERSIONS.items() if d}
    out.update({name: (lambda d=d: window_attention(qkv, *args, defines=d)) for name, d in {**K1R_VERSIONS, **K1Q_VERSIONS}.items()})
    for off in (('NO_QK',), ('NO_PV',), ('NO_SOFTMAX',), ('NO_QK', 'NO_PV', 'NO_SOFTMAX')):
        out['K1, no ' + ', '.join(o[3:] for o in off)] = lambda off=off: window_attention(qkv, *args, defines=off)
    for off in (('NO_QK',), ('NO_PV',), ('NO_SOFTMAX',), ('NO_QK', 'NO_PV', 'NO_SOFTMAX')):
        d = K1M_VERSIONS['K1.M3'] + off
        out['K1.M3, no ' + ', '.join(o[3:] for o in off)] = lambda d=d: window_attention_mma(qkv, *args, defines=d)
    return out
