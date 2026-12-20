"""A dot product as a custom Metal kernel called from PyTorch: the worked example of docs/learning/metal_kernel_tutorial.md.

Three versions, from simplest to fast:
  dot_atomic  one thread per element; every thread adds its product to one total with an atomic add.
  dot_simd    each thread sums many elements, a SIMD-group adds its 32 sums with simd_sum, one atomic add per SIMD-group.
  dot_tg      as dot_simd, then the SIMD-groups of a threadgroup combine in threadgroup memory, and each threadgroup writes
              one partial sum; a second, tiny step adds the partials. No atomics, so the result is the same every run.
Run from the repository root:  .venv/bin/python docs/learning/code/metal_dot.py
"""
import time
import torch

SRC = r"""
#include <metal_stdlib>
using namespace metal;

// Version 1: one thread per element, one atomic add each.
kernel void dot_atomic(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                       device atomic_float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;                                    // the last threadgroup may reach past the end
    atomic_fetch_add_explicit(out, x[i] * y[i], memory_order_relaxed);
}

// Version 2: a grid-stride loop, then a SIMD-group sum; one atomic add per 32 threads.
kernel void dot_simd(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                     device atomic_float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                     uint i [[thread_position_in_grid]], uint nthreads [[threads_per_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float s = 0.0f;
    for (uint k = i; k < n; k += nthreads) s += x[k] * y[k];   // neighbouring threads read neighbouring elements
    s = simd_sum(s);                                       // the 32 threads of the SIMD-group add their sums
    if (lane == 0) atomic_fetch_add_explicit(out, s, memory_order_relaxed);
}

// Version 3: as version 2, then the threadgroup's SIMD-groups combine their sums in threadgroup memory; one partial sum
// per threadgroup, written without atomics. Templated so that one source serves fp32 and fp16 inputs (fp32 sums).
template <typename T>
void dot_tg(device const T* x, device const T* y, device float* partial, uint n,
            uint i, uint nthreads, uint g, uint t, uint lane, uint sg, uint nsg, threadgroup float* sums) {
    float s = 0.0f;
    for (uint k = i; k < n; k += nthreads) s += float(x[k]) * float(y[k]);
    s = simd_sum(s);
    if (lane == 0) sums[sg] = s;                           // one value per SIMD-group
    threadgroup_barrier(mem_flags::mem_threadgroup);       // wait until every SIMD-group has written
    if (sg == 0) {
        s = lane < nsg ? sums[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) partial[g] = s;
    }
}

#define DOT_TG(NAME, T) \
[[max_total_threads_per_threadgroup(1024)]] kernel void NAME( \
        device const T* x [[buffer(0)]], device const T* y [[buffer(1)]], device float* partial [[buffer(2)]], \
        constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]], uint nthreads [[threads_per_grid]], \
        uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
        uint nsg [[simdgroups_per_threadgroup]]) { \
    threadgroup float sums[32]; \
    dot_tg<T>(x, y, partial, n, i, nthreads, g, t, lane, sg, nsg, sums); \
}
DOT_TG(dot_tg_float, float)
DOT_TG(dot_tg_half, half)
"""

lib = torch.mps.compile_shader(SRC)        # compiled once, at run time, by the Metal compiler inside macOS


def dot_atomic(x, y):
    out = torch.zeros(1, device='mps')
    lib.dot_atomic(x, y, out, x.numel(), threads=x.numel(), group_size=256)
    return out[0]


def dot_simd(x, y, groups=1024, size=256):
    out = torch.zeros(1, device='mps')
    lib.dot_simd(x, y, out, x.numel(), threads=groups * size, group_size=size)
    return out[0]


def dot_tg(x, y, groups=1024, size=256):
    assert x.shape == y.shape and x.dtype == y.dtype and x.device.type == 'mps'
    x, y = x.contiguous(), y.contiguous()  # the kernel sees raw memory: it ignores strides
    partial = torch.empty(groups, device='mps')
    kern = lib.dot_tg_half if x.dtype == torch.float16 else lib.dot_tg_float
    kern(x, y, partial, x.numel(), threads=groups * size, group_size=size)
    return partial.sum()                   # second step: add 1024 partial sums


def timed(f, *a, reps=20):
    f(*a); torch.mps.synchronize()         # warm-up; kernels run asynchronously, so wait before reading the clock
    t = time.perf_counter()
    for _ in range(reps):
        f(*a)
    torch.mps.synchronize()
    return (time.perf_counter() - t) / reps * 1000


if __name__ == '__main__':
    n = 1 << 24                            # 16.8 million elements, 64 MB per fp32 vector
    x, y = torch.randn(n, device='mps'), torch.randn(n, device='mps')
    exact = torch.dot(x.cpu().double(), y.cpu().double()).item()
    print(f'n = {n}; exact (float64 on the CPU) = {exact:.4f}')
    for name, f in [('torch.dot', torch.dot), ('dot_atomic', dot_atomic), ('dot_simd', dot_simd), ('dot_tg', dot_tg)]:
        v = f(x, y).item()
        ms = timed(f, x, y)
        print(f'{name:11s} {v:14.4f}  error {abs(v - exact):9.4f}  {ms:7.2f} ms  {2 * 4 * n / ms / 1e6:6.0f} GB/s')
    xh, yh = x.half(), y.half()
    exact_h = torch.dot(xh.cpu().double(), yh.cpu().double()).item()
    for name, f in [('torch.dot fp16', torch.dot), ('dot_tg fp16', dot_tg)]:
        v = f(xh, yh).item()
        print(f'{name:15s} {v:14.4f}  error {abs(v - exact_h):9.4f}  {timed(f, xh, yh):7.2f} ms')
    print('dot_tg on a strided view x[::2]:', f'{dot_tg(x[::2], y[::2]).item():.4f}', 'vs', f'{torch.dot(x[::2], y[::2]).item():.4f}')
