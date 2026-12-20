"""CUDA versions of the K kernels (flags K1-C to K4-C; docs/performance/optimizations.md), for NVIDIA GPUs. Each function has
the same signature and result as its Metal counterpart in kernels.py, so the model's K branches only choose the module.

They are compiled once, on first use, with torch.utils.cpp_extension.load_inline (nvcc must be installed; the build is cached
in ~/.cache/torch_extensions). Each kernel follows the design of its Metal original:
  K1-C  window attention: one block per (image, window, head), one thread per query pixel; Q, K and V read straight from qkv
        at each pixel's place in the image (shift and partition by addressing), position bias and shift mask computed in the
        kernel, keys and values staged 32 at a time in shared memory, online softmax in fp32.
  K2-C  category attention: the same core, pixels read and written through the category sort order.
  K3-C  dictionary-attention scores: normalise, score, per-token scale, softmax and argmax; four threads per pixel, combined
        with warp shuffles.
  K4-C  the FFN's middle: GELU, 5 x 5 depthwise convolution, bias, GELU and residual add; a block 16 pixels wide and 128 tall
        staged in shared memory, 8 pixels down a column per thread with the window sliding in registers.
"""
import torch

CPP = r"""
#include <torch/extension.h>
torch::Tensor window_attention(torch::Tensor qkv, torch::Tensor table, int64_t H, int64_t W, int64_t heads, int64_t shift, double scale);
torch::Tensor category_attention(torch::Tensor qkv, torch::Tensor idx, int64_t heads, double scale);
std::vector<torch::Tensor> dictionary_scores(torch::Tensor q, torch::Tensor kf);
torch::Tensor ffn_mid(torch::Tensor h0, int64_t H, int64_t W, torch::Tensor wt, torch::Tensor bias);
"""

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__half x) { return __half2float(x); }
template <typename T> __device__ __forceinline__ T fromf(float x);
template <> __device__ __forceinline__ float fromf<float>(float x) { return x; }
template <> __device__ __forceinline__ __half fromf<__half>(float x) { return __float2half_rn(x); }

constexpr int WS = 16, N = 256, D = 35, BK = 32, TB = (2 * WS - 1) * (2 * WS - 1);

__device__ __forceinline__ int region(int s, int size, int shift) {     // calculate_mask's three slices along one axis
    return s < size - WS ? 0 : (s < size - shift ? 1 : 2);
}

// ---- K1-C: window attention ----
template <typename T>
__global__ void __launch_bounds__(256) window_attention_k(const T* __restrict__ qkv, T* __restrict__ out,
        const T* __restrict__ table, int H, int W, int heads, int shift, float scale) {
    __shared__ float Ks[BK * D], Vs[BK * D], bias[TB];
    const int g = blockIdx.x, t = threadIdx.x;
    const int C = heads * D, nwx = W / WS, nw = nwx * (H / WS);
    const int head = g % heads, win = (g / heads) % nw, b = g / (heads * nw);
    const int wy = win / nwx, wx = win % nwx;
    const T* img = qkv + (long)b * H * W * 3 * C;
    for (int e = t; e < TB; e += N) bias[e] = tof(table[e * heads + head]);
    const int ly = t / WS, lx = t % WS, sy = wy * WS + ly, sx = wx * WS + lx;
    const long p = (long)((sy + shift) % H) * W + (sx + shift) % W;
    const int rq = shift > 0 ? region(sy, H, shift) * 3 + region(sx, W, shift) : 0;
    float q[D], acc[D];
    #pragma unroll
    for (int k = 0; k < D; k++) { q[k] = tof(img[p * 3 * C + head * D + k]) * scale; acc[k] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int kb = 0; kb < N; kb += BK) {
        __syncthreads();
        for (int e = t; e < BK * D; e += N) {
            const int j = kb + e / D, k = e % D;
            const int jy = wy * WS + j / WS, jx = wx * WS + j % WS;
            const long pj = (long)((jy + shift) % H) * W + (jx + shift) % W;
            Ks[e] = tof(img[pj * 3 * C + C + head * D + k]);
            Vs[e] = tof(img[pj * 3 * C + 2 * C + head * D + k]);
        }
        __syncthreads();
        float s[BK], mb = m;
        #pragma unroll
        for (int jj = 0; jj < BK; jj++) {
            const int j = kb + jj, jly = j / WS, jlx = j % WS;
            float d = 0.0f;
            #pragma unroll
            for (int k = 0; k < D; k++) d += q[k] * Ks[jj * D + k];
            d += bias[(ly - jly + WS - 1) * (2 * WS - 1) + (lx - jlx + WS - 1)];
            if (shift > 0) {
                const int rk = region(wy * WS + jly, H, shift) * 3 + region(wx * WS + jlx, W, shift);
                if (rk != rq) d -= 100.0f;
            }
            s[jj] = d; mb = fmaxf(mb, d);
        }
        const float corr = __expf(m - mb);
        l *= corr;
        #pragma unroll
        for (int k = 0; k < D; k++) acc[k] *= corr;
        #pragma unroll
        for (int jj = 0; jj < BK; jj++) {
            const float e = __expf(s[jj] - mb);
            l += e;
            #pragma unroll
            for (int k = 0; k < D; k++) acc[k] += e * Vs[jj * D + k];
        }
        m = mb;
    }
    T* o = out + ((long)b * H * W + p) * C + head * D;
    const float r = 1.0f / l;
    #pragma unroll
    for (int k = 0; k < D; k++) o[k] = fromf<T>(acc[k] * r);
}

// ---- K2-C: category attention ----
__device__ __forceinline__ long sorted_pixel(const long* idx, int i, int n) { return idx[i < n ? i : 2 * n - 1 - i]; }

template <typename T>
__global__ void __launch_bounds__(256) category_attention_k(const T* __restrict__ qkv, const long* __restrict__ sidx,
        T* __restrict__ out, int n, int heads, float scale) {
    __shared__ float Ks[BK * D], Vs[BK * D];
    const int g = blockIdx.x, t = threadIdx.x;
    const int C = heads * D, groups = (n + N - 1) / N;
    const int head = g % heads, grp = (g / heads) % groups, b = g / heads / groups;
    const T* img = qkv + (long)b * n * 3 * C;
    const long* idx = sidx + (long)b * n;
    const int qi = grp * N + t;
    const long p = sorted_pixel(idx, qi, n);
    float q[D], acc[D];
    #pragma unroll
    for (int k = 0; k < D; k++) { q[k] = tof(img[p * 3 * C + head * D + k]) * scale; acc[k] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int kb = 0; kb < N; kb += BK) {
        __syncthreads();
        for (int e = t; e < BK * D; e += N) {
            const int j = kb + e / D, k = e % D;
            const long pj = sorted_pixel(idx, grp * N + j, n);
            Ks[e] = tof(img[pj * 3 * C + C + head * D + k]);
            Vs[e] = tof(img[pj * 3 * C + 2 * C + head * D + k]);
        }
        __syncthreads();
        float s[BK], mb = m;
        #pragma unroll
        for (int jj = 0; jj < BK; jj++) {
            float d = 0.0f;
            #pragma unroll
            for (int k = 0; k < D; k++) d += q[k] * Ks[jj * D + k];
            s[jj] = d; mb = fmaxf(mb, d);
        }
        const float corr = __expf(m - mb);
        l *= corr;
        #pragma unroll
        for (int k = 0; k < D; k++) acc[k] *= corr;
        #pragma unroll
        for (int jj = 0; jj < BK; jj++) {
            const float e = __expf(s[jj] - mb);
            l += e;
            #pragma unroll
            for (int k = 0; k < D; k++) acc[k] += e * Vs[jj * D + k];
        }
        m = mb;
    }
    if (qi < n) {
        T* o = out + ((long)b * n + p) * C + head * D;
        const float r = 1.0f / l;
        #pragma unroll
        for (int k = 0; k < D; k++) o[k] = fromf<T>(acc[k] * r);
    }
}

// ---- K3-C: dictionary-attention scores ----
constexpr int M = 128, RC = 20, TPT = M / 4, PPG = 64;
template <typename T>
__global__ void __launch_bounds__(256) dict_scores_k(const T* __restrict__ q, const float* __restrict__ kf,
        T* __restrict__ sim, long* __restrict__ ids, int n) {
    __shared__ float K[M * RC];
    const int t = threadIdx.x;
    for (int e = t; e < M * RC; e += 256) K[e] = kf[e];
    __syncthreads();
    const long p = (long)blockIdx.x * PPG + t / 4;
    const int sub = t % 4;
    const bool live = p < n;                      // all four lanes of a pixel agree, so the shuffles below stay in step
    float qv[RC], nn = 0.0f;
    #pragma unroll
    for (int k = 0; k < RC; k++) { qv[k] = live ? tof(q[p * RC + k]) : 0.0f; nn += qv[k] * qv[k]; }
    const float inv = 1.0f / fmaxf(sqrtf(nn), 1e-12f);   // F.normalize
    float s[TPT], mx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < TPT; i++) {
        const int tk = sub + 4 * i;
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < RC; k++) d += qv[k] * K[tk * RC + k];
        s[i] = d * inv; mx = fmaxf(mx, s[i]);
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < TPT; i++) { s[i] = expf(s[i] - mx); sum += s[i]; }
    sum += __shfl_xor_sync(0xffffffff, sum, 1); sum += __shfl_xor_sync(0xffffffff, sum, 2);
    const float r = 1.0f / sum;
    float best = -1.0f; int bi = 0;                 // argmax on the stored (rounded) weights, first index on ties
    #pragma unroll
    for (int i = 0; i < TPT; i++) {
        const T w = fromf<T>(s[i] * r);
        if (live) sim[p * M + sub + 4 * i] = w;
        if (tof(w) > best) { best = tof(w); bi = sub + 4 * i; }
    }
    for (int x = 1; x <= 2; x <<= 1) {
        const float ob = __shfl_xor_sync(0xffffffff, best, x); const int oi = __shfl_xor_sync(0xffffffff, bi, x);
        if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
    }
    if (live && sub == 0) ids[p] = bi;
}

// ---- K4-C: the FFN's middle ----
constexpr int RPT = 8, TX = 16, TY = 16 * RPT, R = 2, SX = TX + 2 * R, SY = TY + 2 * R;
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }
template <typename T>
__global__ void __launch_bounds__(256) ffn_mid_k(const T* __restrict__ h0, T* __restrict__ out, const float* __restrict__ wt,
        const float* __restrict__ bias, int H, int W) {
    __shared__ float S[SX * SY];
    const int g = blockIdx.x, t = threadIdx.x;
    const int tx = (W + TX - 1) / TX, ty = (H + TY - 1) / TY;
    const int c = g / (tx * ty), blk = g % (tx * ty);
    const int y0 = (blk / tx) * TY, x0 = (blk % tx) * TX;
    const T* src = h0 + (long)c * H * W;
    for (int e = t; e < SX * SY; e += 256) {
        const int y = y0 + e / SX - R, x = x0 + e % SX - R;
        S[e] = (y >= 0 && y < H && x >= 0 && x < W) ? gelu(tof(src[(long)y * W + x])) : 0.0f;
    }
    __syncthreads();
    const int lx = t % TX, ly = (t / TX) * RPT, x = x0 + lx;
    if (x >= W) return;
    float k[25];
    #pragma unroll
    for (int i = 0; i < 25; i++) k[i] = wt[c * 25 + i];
    const float bb = bias[c];
    float win[5][5];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 5; j++) win[i + 1][j] = S[(ly + i) * SX + lx + j];
    #pragma unroll
    for (int r = 0; r < RPT; r++) {
        const int y = y0 + ly + r;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 5; j++) win[i][j] = win[i + 1][j];
        #pragma unroll
        for (int j = 0; j < 5; j++) win[4][j] = S[(ly + r + 4) * SX + lx + j];
        if (y >= H) break;
        float acc = 0.0f;                        // the taps first, then the bias (as PyTorch): less rounding
        #pragma unroll
        for (int i = 0; i < 5; i++)
            #pragma unroll
            for (int j = 0; j < 5; j++) acc += k[i * 5 + j] * win[i][j];
        out[(long)c * H * W + (long)y * W + x] = fromf<T>(win[2][2] + gelu(acc + bb));
    }
}

// ---- launchers ----
#define DISPATCH(T_, FN) \
    if (T_ == torch::kHalf) { using T = __half; FN; } else { TORCH_CHECK(T_ == torch::kFloat, "fp16 or fp32 only"); using T = float; FN; }
template <typename T> static T* P(torch::Tensor& x) { return reinterpret_cast<T*>(x.data_ptr()); }

torch::Tensor window_attention(torch::Tensor qkv, torch::Tensor table, int64_t H, int64_t W, int64_t heads, int64_t shift, double scale) {
    qkv = qkv.contiguous(); table = table.to(qkv.dtype()).contiguous();
    const int64_t b = qkv.size(0), c = qkv.size(2) / 3;
    auto out = torch::empty({b, qkv.size(1), c}, qkv.options());
    const int groups = b * (H / WS) * (W / WS) * heads;
    auto st = at::cuda::getCurrentCUDAStream();
    DISPATCH(qkv.scalar_type(), (window_attention_k<T><<<groups, 256, 0, st>>>(P<T>(qkv), P<T>(out), P<T>(table), H, W, heads, shift, (float)scale)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor category_attention(torch::Tensor qkv, torch::Tensor idx, int64_t heads, double scale) {
    qkv = qkv.contiguous(); idx = idx.to(torch::kLong).contiguous();
    const int64_t b = qkv.size(0), n = qkv.size(1), c = qkv.size(2) / 3;
    auto out = torch::empty({b, n, c}, qkv.options());
    const int groups = b * ((n + N - 1) / N) * heads;
    auto st = at::cuda::getCurrentCUDAStream();
    DISPATCH(qkv.scalar_type(), (category_attention_k<T><<<groups, 256, 0, st>>>(P<T>(qkv), P<long>(idx), P<T>(out), n, heads, (float)scale)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> dictionary_scores(torch::Tensor q, torch::Tensor kf) {
    q = q.contiguous(); kf = kf.to(torch::kFloat).contiguous();
    const int64_t b = q.size(0), n = q.size(1);
    auto sim = torch::empty({b, n, M}, q.options());
    auto ids = torch::empty({b, n}, q.options().dtype(torch::kLong));
    auto st = at::cuda::getCurrentCUDAStream();
    for (int64_t i = 0; i < b; i++) {            // the keys differ per image (the dictionary is refined per image)
        auto qi = q[i], ki = kf[i], si = sim[i], ii = ids[i];
        DISPATCH(q.scalar_type(), (dict_scores_k<T><<<(n + PPG - 1) / PPG, 256, 0, st>>>(P<T>(qi), P<float>(ki), P<T>(si), P<long>(ii), n)));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sim, ids};
}

torch::Tensor ffn_mid(torch::Tensor h0, int64_t H, int64_t W, torch::Tensor wt, torch::Tensor bias) {
    h0 = h0.contiguous();
    const int64_t c = h0.size(0);
    wt = wt.to(h0.device(), torch::kFloat).reshape({c, 25}).contiguous(); bias = bias.to(h0.device(), torch::kFloat).contiguous();
    auto out = torch::empty_like(h0);
    const int groups = c * ((H + TY - 1) / TY) * ((W + TX - 1) / TX);
    auto st = at::cuda::getCurrentCUDAStream();
    DISPATCH(h0.scalar_type(), (ffn_mid_k<T><<<groups, 256, 0, st>>>(P<T>(h0), P<T>(out), P<float>(wt), P<float>(bias), H, W)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_mod = None


def _lib():
    global _mod
    if _mod is None:
        import os, sys
        from torch.utils.cpp_extension import load_inline
        # the build runs ninja (installed in this venv) and nvcc (CUDA's bin folder), which may not be on PATH
        extra = [os.path.dirname(sys.executable), os.path.join(os.environ.get('CUDA_HOME', '/usr/local/cuda'), 'bin')]
        os.environ['PATH'] = os.pathsep.join(extra + [os.environ.get('PATH', '')])
        _mod = load_inline('fast_atd_kernels', CPP, cuda_sources=CUDA,
                           functions=['window_attention', 'category_attention', 'dictionary_scores', 'ffn_mid'],
                           extra_cuda_cflags=['-O3'], verbose=False)
    return _mod


def window_attention(qkv, h, w, heads, shift, scale, table, defines=()):
    """K1-C: as kernels.window_attention. qkv (b, h*w, 3*heads*35) in image order; returns (b, h*w, heads*35)."""
    b, n, c3 = qkv.shape
    assert n == h * w and h % 16 == 0 and w % 16 == 0 and c3 == 3 * heads * 35
    return _lib().window_attention(qkv, table.to(qkv.device), h, w, heads, shift, float(scale))


def category_attention(qkv, sort_idx, heads, scale, defines=()):
    """K2-C: as kernels.category_attention."""
    b, n, c3 = qkv.shape
    assert c3 // 3 == heads * 35 and n >= 256
    return _lib().category_attention(qkv, sort_idx, heads, float(scale))


def dictionary_scores(q, kf, defines=()):
    """K3-C: as kernels.dictionary_scores. Returns (sim, ids)."""
    assert q.shape[-1] == 20 and kf.shape[1] == 128
    sim, ids = _lib().dictionary_scores(q, kf)
    return sim, ids


def ffn_mid(h0, h, w, weight, bias, defines=()):
    """K4-C: as kernels.ffn_mid. h0 (channels, h*w) channels first; returns gelu(h0) + gelu(dwconv5x5(gelu(h0)) + bias)."""
    c, n = h0.shape
    assert n == h * w and tuple(weight.shape) == (c, 1, 5, 5)
    return _lib().ffn_mid(h0, h, w, weight, bias)
