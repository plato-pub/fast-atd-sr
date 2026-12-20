"""Raw arithmetic rate of the GPU: kernels that do nothing but 8 x 8 SIMD-group matrix multiplies (simdgroup_matrix), or nothing
but ordinary fused multiply-adds, with 8 independent accumulators per thread so the pipeline stays full. Reports TFLOPS (a
multiply-add counts as 2). Run from src/fast:  ../../.venv/bin/python bench_rate.py"""
import statistics, time, torch

SRC = r'''
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
constant constexpr int ITERS = 2048;

template <typename TI, typename TA>
inline void mma_loop(device float* out, uint g) {
    simdgroup_matrix<TI, 8, 8> a = make_filled_simdgroup_matrix<TI, 8, 8>(TI(0.001f)), b = make_filled_simdgroup_matrix<TI, 8, 8>(TI(0.002f));
    simdgroup_matrix<TA, 8, 8> c[8];
    for (int i = 0; i < 8; i++) c[i] = make_filled_simdgroup_matrix<TA, 8, 8>(TA(0.0f));
    for (int it = 0; it < ITERS; it++)
        for (int i = 0; i < 8; i++) simdgroup_multiply_accumulate(c[i], a, b, c[i]);
    float s = 0; for (int i = 0; i < 8; i++) s += float(c[i].thread_elements()[0]);
    out[g] = s;
}
kernel void mma_float(device float* out [[buffer(0)]], uint g [[thread_position_in_grid]]) { mma_loop<float, float>(out, g); }
kernel void mma_half(device float* out [[buffer(0)]], uint g [[thread_position_in_grid]]) { mma_loop<half, half>(out, g); }
kernel void mma_half_in_float_acc(device float* out [[buffer(0)]], uint g [[thread_position_in_grid]]) { mma_loop<half, float>(out, g); }

template <typename T>
inline void fma_loop(device float* out, uint g) {
    T a[8], b = T(0.999f), c = T(0.001f);
    for (int i = 0; i < 8; i++) a[i] = T(g % 7 + i);
    for (int it = 0; it < ITERS * 8; it++)
        for (int i = 0; i < 8; i++) a[i] = fma(a[i], b, c);
    float s = 0; for (int i = 0; i < 8; i++) s += float(a[i]);
    out[g] = s;
}
kernel void fma_float(device float* out [[buffer(0)]], uint g [[thread_position_in_grid]]) { fma_loop<float>(out, g); }
kernel void fma_half(device float* out [[buffer(0)]], uint g [[thread_position_in_grid]]) { fma_loop<half>(out, g); }
'''
lib = torch.mps.compile_shader(SRC)
THREADS, GROUP, ITERS = 256 * 2048, 256, 2048
out = torch.zeros(THREADS, device='mps')
flops = {  # per launch
    'mma': THREADS / 32 * ITERS * 8 * (2 * 8 * 8 * 8),      # per SIMD group: ITERS x 8 multiplies of 8x8x8
    'fma': THREADS * ITERS * 8 * 8 * 2,
}
for name in ['mma_float', 'mma_half', 'mma_half_in_float_acc', 'fma_float', 'fma_half']:
    k = getattr(lib, name)
    for _ in range(3): k(out, threads=THREADS, group_size=GROUP)
    torch.mps.synchronize()
    ts = []
    for _ in range(10):
        t = time.perf_counter(); k(out, threads=THREADS, group_size=GROUP); torch.mps.synchronize(); ts.append(time.perf_counter() - t)
    tm = statistics.median(ts)
    print(f'{name:24s} {tm * 1e3:8.2f} ms  {flops[name[:3]] / tm / 1e12:6.2f} TFLOPS')
