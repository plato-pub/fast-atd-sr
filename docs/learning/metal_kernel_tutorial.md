# Writing a custom GPU kernel on Apple Silicon

This tutorial covers what this project's kernels (K1 to K4) are made of: how a piece of Metal source code becomes work on the
Apple GPU when PyTorch calls it, which tools are involved, and how to check that a kernel is right and fast. The worked
example is a dot product, in three versions, from a first attempt to one faster than `torch.dot`. Its full source is
[`code/metal_dot.py`](code/metal_dot.py); run it from the repository root with
`.venv/bin/python docs/learning/code/metal_dot.py`.

Numbers are from the M4 Pro MacBook Pro ([hardware spec](../hardware/apple-m4-pro-macbook-pro-spec.md)): 20 GPU cores, 273 GB/s
nominal memory bandwidth, unified memory, PyTorch 2.14.1 on macOS.

## 1. When a custom kernel is worth writing

PyTorch on Apple GPUs (the `mps` device) runs each operation as one or more GPU programs, which Metal calls *kernels*. Each
kernel reads its inputs from memory and writes its output back. When a model does several cheap steps in a row (a GELU,
a convolution, another GELU, an add), most of the time goes into moving the same data in and out of memory four times,
not into the arithmetic. A custom kernel can do all the steps while the data is on the chip and write the result once.
That is *fusion*, and it is what every K flag here does: K4, for example, makes the FFN's middle steps twice as fast
([optimizations.md, K4](../performance/optimizations.md#k4-fused-ffn-middle)).

A custom kernel is not worth it for a step PyTorch already does near the hardware's limit, such as a large matrix multiply,
unless the kernel can also remove the passes around it.

## 2. The pieces

| Piece | What it is |
|---|---|
| Apple GPU | Cores that each run many *SIMD-groups* of 32 threads in lockstep (Metal's name for a CUDA warp). |
| Unified memory | The CPU and GPU share one memory. A tensor on `mps` lives in a Metal buffer; there is no copy to a separate GPU memory. |
| Metal | Apple's GPU programming interface: devices, buffers, command queues, compute pipelines. |
| Metal Shading Language (MSL) | The language kernels are written in: a dialect of C++ with GPU additions, such as address spaces, attributes and SIMD-group functions. |
| AIR | Apple's intermediate representation, an LLVM-based code that MSL compiles to. A `.metallib` file is a library of AIR functions. |
| GPU driver compiler | Turns AIR into the machine code of the particular GPU when a *pipeline state* is created. macOS caches the result. |
| `torch.mps.compile_shader` | PyTorch's way to compile MSL source at run time and call its kernels on `mps` tensors. |

## 3. From source to running kernel

```mermaid
flowchart LR
  A["MSL source<br/>(a Python string)"] --> B["torch.mps.compile_shader<br/>expands #include of PyTorch's Metal headers"]
  B --> C["Metal compiler in macOS<br/>(newLibraryWithSource)<br/>MSL → AIR, in memory"]
  C --> D["library object<br/>lib.dot_tg_float"]
  D --> E["first call: pipeline state<br/>AIR → GPU machine code<br/>(driver, cached)"]
  E --> F["each call: bind arguments,<br/>dispatch threads on PyTorch's<br/>MPS command stream"]
  F --> G["GPU runs it, in order with<br/>PyTorch's own operations"]
```

Step by step, for the example:

1. **Source.** The kernel is MSL in a Python string (`SRC` in the example). Nothing needs to be installed: macOS includes the
   Metal compiler in its Metal framework, so nothing else is needed, not even Xcode.
2. **Compile.** `lib = torch.mps.compile_shader(SRC)` expands `#include` lines that name PyTorch's own Metal headers (under
   `torch/include`, such as `<c10/metal/utils.h>`), then hands the text to Metal's runtime compiler. A syntax error comes back
   at once as a Python `SyntaxError` with the compiler's message, line and column:
   ```
   SyntaxError: program_source:1:79: error: use of undeclared identifier 'y'
   ```
   Compile each source once and keep the library: the example does it at import, and the project's
   [`kernels.py`](../../src/fast/kernels.py) caches one library per source and set of `#define`s (`compiled()`).
3. **Look up a kernel.** `lib.dot_tg_float` is a kernel object for the `kernel` function of that name. It reports
   `max_threads_per_threadgroup`, `thread_execution_width` (32) and `static_thread_group_memory_length`.
4. **Call it.** `kern(x, y, partial, n, threads=..., group_size=...)`:
   - **Arguments bind by position** to `[[buffer(0)]]`, `[[buffer(1)]]` and so on. A tensor is bound as its Metal buffer,
     starting at its storage offset; a Python `float` as a 32-bit float; a Python `int` as a **64-bit** integer; a list of
     numbers as an array.
   - **`threads`** is the total number of threads in the grid, and **`group_size`** the threads per threadgroup. With neither,
     PyTorch launches one thread per element of the first tensor. The grid need not be a multiple of the group size: the last
     threadgroup is then smaller (with 1000 threads in groups of 64, the last group has 40), so kernels must check bounds.
   - The kernel is **queued on PyTorch's MPS stream**, after the operations already queued and before later ones, so its
     output can feed `torch` operations directly. The call returns before the GPU has run it.
5. **Wait, when you need to.** Reading a value with `.item()` or `.cpu()` waits for the GPU. For timing, call
   `torch.mps.synchronize()` before reading the clock.

**Offline compilation**, used by apps and C++ extensions that ship a precompiled library: `xcrun -sdk macosx metal -c k.metal
-o k.air` then `xcrun -sdk macosx metallib k.air -o k.metallib`, loaded at run time with `newLibraryWithURL`. Those tools come
with full Xcode, not with the command-line tools (recent Xcode versions download the Metal toolchain as a separate
component). `compile_shader` takes only source, so this project does not use them.

**Other ways to run a custom kernel from Python:**
- **A PyTorch C++ extension** in Objective-C++ (`.mm`), built with `torch.utils.cpp_extension`. It gets the tensor's
  `MTLBuffer` and PyTorch's current MPS stream, then encodes the dispatch itself. This is more work, but it can register a
  proper `torch` operator.
- **MLX's `mx.fast.metal_kernel`,** for MLX arrays. It takes only the kernel's body and writes the signature for you.

## 4. The execution model in one page

A launch is a **grid** of threads, cut into **threadgroups**. A threadgroup runs on one GPU core, and its threads can share
**threadgroup memory** (32 KiB) and wait for each other at a **barrier**. Inside a threadgroup, threads run in SIMD-groups of
32, which can exchange registers directly (`simd_sum`, `simd_shuffle_xor`) without memory or barriers.

A kernel learns where it is from attributes on its parameters:

| Attribute | Meaning |
|---|---|
| `[[thread_position_in_grid]]` | this thread's index in the whole grid |
| `[[threads_per_grid]]` | the grid's size |
| `[[threadgroup_position_in_grid]]` | which threadgroup |
| `[[thread_position_in_threadgroup]]` | index within the threadgroup |
| `[[thread_index_in_simdgroup]]` | lane, 0 to 31 |
| `[[simdgroup_index_in_threadgroup]]`, `[[simdgroups_per_threadgroup]]` | which SIMD-group, and how many |

Address spaces tell the compiler where a pointer points: `device` (buffers in memory, read and written), `constant` (small
read-only values, cached; the right place for scalars such as `n`), `threadgroup` (the shared on-chip memory) and `thread`
(registers, the default for local variables).

## 5. The example: a dot product

The dot product of `x` and `y` multiplies them element by element and adds up the products. The multiplying is easy to
spread over threads; the adding up is the part that needs design, because millions of threads must combine into one number.
Each version below is in `SRC` in [`metal_dot.py`](code/metal_dot.py).

### Version 1: one thread per element, one atomic add each

```cpp
kernel void dot_atomic(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                       device atomic_float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;                                    // the last threadgroup may reach past the end
    atomic_fetch_add_explicit(out, x[i] * y[i], memory_order_relaxed);
}
```

```python
out = torch.zeros(1, device='mps')
lib.dot_atomic(x, y, out, x.numel(), threads=x.numel(), group_size=256)
```

This is the shortest correct version: each thread adds its product to one total, and the atomic add stops two threads from
overwriting each other's update. It has two flaws. Sixteen million threads queue to update one number. And the order of
the additions changes from run to run, so the result does too, and adding millions of numbers one at a time to a large
running total loses precision.

### Version 2: sum in registers, then across the SIMD-group

```cpp
kernel void dot_simd(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                     device atomic_float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                     uint i [[thread_position_in_grid]], uint nthreads [[threads_per_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float s = 0.0f;
    for (uint k = i; k < n; k += nthreads) s += x[k] * y[k];   // neighbouring threads read neighbouring elements
    s = simd_sum(s);                                       // the 32 threads of the SIMD-group add their sums
    if (lane == 0) atomic_fetch_add_explicit(out, s, memory_order_relaxed);
}
```

Launched with a fixed grid (1024 threadgroups of 256 threads), each thread walks the vector in steps of the grid's size: a
*grid-stride loop*. At each step the 32 threads of a SIMD-group read 32 consecutive floats, which the memory system serves
as one wide read. Each thread keeps its own sum in a register, `simd_sum` adds the 32 sums in a few instructions, and only
lane 0 touches the atomic: 8192 atomic adds instead of 16.8 million.

### Version 3: combine the threadgroup, no atomics

```cpp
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
```

The SIMD-groups of a threadgroup (8 of them for 256 threads) leave their sums in threadgroup memory. After the barrier the
first SIMD-group adds those 8 numbers and writes one partial sum per threadgroup, at its own index, so no atomics are
needed. A second step adds the 1024 partial sums; here that is simply `partial.sum()` in PyTorch, which is too small to
matter. Every addition now happens in a fixed order, so the result is the same on every run.

Two details make this version reusable. Templates mean one source serves both precisions. Each input is converted to
`float` before multiplying, so fp16 inputs are summed in fp32:

```cpp
#define DOT_TG(NAME, T) \
[[max_total_threads_per_threadgroup(1024)]] kernel void NAME(device const T* x [[buffer(0)]], ... ) { \
    threadgroup float sums[32]; \
    dot_tg<T>(x, y, partial, n, i, nthreads, g, t, lane, sg, nsg, sums); \
}
DOT_TG(dot_tg_float, float)
DOT_TG(dot_tg_half, half)
```

The Python side picks the instance and makes the inputs contiguous: a kernel sees raw memory and ignores strides.

```python
def dot_tg(x, y, groups=1024, size=256):
    x, y = x.contiguous(), y.contiguous()
    partial = torch.empty(groups, device='mps')
    kern = lib.dot_tg_half if x.dtype == torch.float16 else lib.dot_tg_float
    kern(x, y, partial, x.numel(), threads=groups * size, group_size=size)
    return partial.sum()
```

### Results

16.8 million elements (64 MB per fp32 vector); error against a float64 dot product on the CPU; 20 calls after a warm-up:

| Version | Time | Effective bandwidth | Error |
|---|---:|---:|---:|
| `torch.dot` | 0.66 ms | 203 GB/s | 0.0000 |
| Version 1, `dot_atomic` | 0.92 ms | 146 GB/s | 0.0491 |
| Version 2, `dot_simd` | 0.55 ms | 246 GB/s | 0.0076 |
| Version 3, `dot_tg` | 0.56 ms | 242 GB/s | 0.0000 |
| `torch.dot`, fp16 inputs | 0.39 ms | | 0.41 |
| Version 3, fp16 inputs | 0.29 ms | | 0.0008 |

- **A dot product is limited by memory, not arithmetic.** It does 2 operations per 8 bytes read. Versions 2 and 3 read at
  about 245 GB/s, 90% of the nominal 273 GB/s, and beat `torch.dot` by 15%.
- **Atomics cost less than you might expect, but they cost accuracy.** Version 1 is only 40% slower; the hardware probably
  combines atomic updates to one address, though we did not investigate. Its error, though, is 0.05 on a total of about
  3000, and it changes every run.
- **The fixed-order version is as fast and as accurate as float64 here.**
- **fp16 inputs:** `torch.dot` returns an fp16 result, rounded to the nearest 2 at this size, which is the 0.41 error.
  Version 3 sums in fp32 and returns fp32, so it reads half the bytes and is still accurate.

## 6. Checking that a kernel is right

The project's rules, which apply to any kernel:

1. **Compare with a float64 reference,** computed by the original code on the CPU, not with the GPU's own fp32 or fp16
   result. Measure PyTorch's own error against the same reference, and require the kernel's error to be no worse (the K tests
   allow 2× PyTorch's error).
2. **Test the edges:** sizes that are not multiples of the threadgroup or block, batches above 1, non-contiguous inputs, and
   values on both sides of any branch (for K4, small and large GELU inputs).
3. **Test the test.** Break the kernel on purpose (drop a bias, wrap instead of pad, transpose a weight) and check that the
   test fails. K4's tests failed for each of five such breakages; a test that passes them is not testing the kernel.
4. **Test the part, not only the whole.** In K4's first test the error of `fc1` and `fc2` hid the fused part's own error. A
   second test of the fused part alone found that adding the bias before the 25 taps cost 3× PyTorch's rounding error, which
   adding it after them fixed.

The tests are in [`tests/`](../../tests/) and run with `.venv/bin/python -m unittest discover -s tests -v`.

## 7. Timing it

- **Synchronise before reading the clock:** kernel calls return before the GPU runs them.
- **Warm up first:** the first call compiles the pipeline.
- **Alternate the things you compare** within one process, so a machine that speeds up or slows down affects both. This
  project's rules: one warm-up, 5 timed runs, drop the fastest and slowest, report the middle 3, rerun if they spread more
  than 1% ([`src/fast/bench_pair.py`](../../src/fast/bench_pair.py)).
- **Convert time into bandwidth or FLOP/s** and compare with the hardware's limits. That shows whether a kernel is limited by
  memory or by computation: K4's first version moved only 50 GB/s, so its limit was the work per pixel, not memory.

## 8. Pitfalls this project ran into

| Pitfall | What happens | What to do |
|---|---|---|
| Python `int` arguments are 64-bit | `constant int&` reads only the low 32 bits: 2³² + 5 arrives as 5 | Use `constant long&`, or keep values below 2³¹ |
| Strided views | The kernel reads raw memory from the storage offset: `x[::2]` arrives as `x[0], x[1], ...` | `.contiguous()` before the call |
| The last threadgroup is partial | Threads past the end read and write out of bounds | Check `i < n`, or size the grid exactly |
| Argument order | Arguments bind to `[[buffer(0)]]`, `[[buffer(1)]]`... by position | Keep the Python call and the signature in the same order |
| Threadgroup memory | 32 KiB per threadgroup at most, and using a lot can lower how many threadgroups a core holds at once | Keep it small; K4's 16 rows per thread (21 KB) was slower than 8 (11 KB), probably for this reason |
| Thread limit | A kernel that uses many registers may allow fewer than 1024 threads per group | Read `max_threads_per_threadgroup`; declare `[[max_total_threads_per_threadgroup(N)]]` |
| Missing maths functions | MSL has no `erf` | Write it (K4 does), and test its accuracy |
| Fast maths | Metal's default compile options allow fast, less exact maths, and `compile_shader` does not expose the options | Use `precise::exp` and the like where it matters, and test against float64 |
| Atomic float sums | The result changes run to run | Fixed-order reductions (version 3) |

## 9. Tools

- **The compiler's messages:** `compile_shader` raises `SyntaxError` with the line and column.
- **Unit tests against float64:** the most useful tool in this project.
- **`torch.mps.profiler.profile()`:** marks each PyTorch operation and kernel with signposts, which Instruments
  shows on a timeline (Metal System Trace). Use it to find which steps take the time.
- **GPU capture:** with `MTL_CAPTURE_ENABLED=1` in the environment,
  `with torch.mps.profiler.metal_capture('trace'):` writes a `.gputrace` file. Xcode's Metal debugger opens it and shows
  each dispatch, its buffers, and per-kernel counters such as occupancy and memory traffic.
- **Metal's validation layers:** `MTL_DEBUG_LAYER=1` checks API use, and `MTL_SHADER_VALIDATION=1` checks for out-of-bounds
  memory access inside kernels. Both are slow; use them while debugging only.

## 10. The kernels in this project

All of them are in [`src/fast/kernels.py`](../../src/fast/kernels.py), each with a section in
[`performance/optimizations.md`](../performance/optimizations.md):

| Kernel | What it fuses | Main ideas |
|---|---|---|
| K1 | Window attention with position bias and shift mask | one threadgroup per window and head, one query per thread, keys and values staged 32 at a time in threadgroup memory, online softmax across those blocks ([details](../performance/k1-window-attention.md)) |
| K2 | Category attention, including the gather into category order and the scatter back | reads pixels through the sort index instead of copying them |
| K3 | Dictionary-attention scores, softmax and argmax | four threads per pixel, combined by `simd_shuffle_xor` |
| K4 | The FFN's GELU, depthwise convolution, GELU and residual add | a block staged in threadgroup memory, a 5 × 5 window sliding down a column in registers |
