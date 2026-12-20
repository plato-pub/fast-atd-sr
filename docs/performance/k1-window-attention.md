# K1: fused window attention, and its matrix-instruction versions

The findings and discussion behind the K1 and K1.M sections of [optimizations.md](optimizations.md). How performance is measured,
and the hardware, are described there. Code: [`src/fast/kernels.py`](../../src/fast/kernels.py); the flags are wired in
`ATDTransformerLayer.forward` in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

## Contents

1. [K1](#1-k1)
2. [How much there was to win](#2-how-much-there-was-to-win)
3. [K1.M: the versions](#3-k1m-the-versions)
4. [The kernels alone](#4-the-kernels-alone)
5. [What the versions show](#5-what-the-versions-show)
6. [Padding](#6-padding)
7. [Memory movement](#7-memory-movement)
8. [Compiler](#8-compiler)
9. [Whole model](#9-whole-model)
10. [Tests and quality](#10-tests-and-quality)
11. [K1.Q: more queries per thread](#11-k1q-more-queries-per-thread)
12. [K1.R: fewer registers](#12-k1r-fewer-registers)
13. [Open questions](#13-open-questions)

## 1. K1

A new Metal kernel, run from PyTorch with `torch.mps.compile_shader` (no Xcode or rebuild needed), that does the whole of window
attention in one pass. One threadgroup handles one window and head, one thread per pixel. Each thread reads its pixel's Q, K and V
straight from the layer's `qkv` tensor at the pixel's place in the image: the cyclic shift is a change of address, so the two
rolls, the window partition, its reverse and their copies disappear. The position bias is read from the 31 × 31 table and the
shift mask is worked out from each pixel's region, inside the kernel, so neither full-size tensor exists. Softmax is computed
online over blocks of 32 keys in fp32, and heads stay at 35 channels.

The arithmetic is plain loops: each thread computes its query's 256 scores as 35-step dot products, and adds each key's weight
times its 35-channel value into its own 35 outputs, one multiply-add at a time, in fp32 registers. One level of tiling is
deliberate: each block of keys and values is loaded once into threadgroup memory and reused by all 256 queries, and since all
threads read the same key at the same moment, the hardware serves it as one broadcast. There is no register tiling across
queries, no vector loads, and the first reads of each pixel are scattered (neighbouring pixels are 630 numbers apart). The rest is
up to the compiler (section 8).

When on, K1 replaces O6, O8 and O9.

## 2. How much there was to win

Before writing K1, a throwaway flag skipped window attention entirely (wrong output). That made the O1–O10 stack 1.39× faster,
5.30 → 3.83 s: window attention costs about 1.48 s of the stack, and that is the most any K1 can save. K1 brings it to about
0.85 s, so at most 0.85 s is left.

## 3. K1.M: the versions

K1 with its two matrix multiplies, scores = Q Kᵀ and output = P V, done by Metal's 8 × 8 SIMD-group matrix instructions
(`simdgroup_matrix`, which MLX's own matmul and attention kernels use) instead of one multiply-add at a time per thread. Addressing,
position bias and mask are K1's. Because it was slower than K1, against expectation, every version is kept and runnable: flag
`K1.Mn` selects version n (`K1M_VERSIONS` in `kernels.py`); with K1 also on, K1.Mn wins.

| Version | Change from the one before |
|---|---|
| **M1** | First version. Heads padded to 40 with zeros in threadgroup memory; 8 SIMD groups of 32 queries (4 row tiles each), 256 threads; keys in blocks of 16; each block's scores go out to threadgroup memory, one lane per query row does the softmax, the weights come back in |
| **M2** | Keys stored transposed in threadgroup memory, so Q Kᵀ reads rows instead of a transposed load |
| **M3** | 16 queries per SIMD group (2 row tiles), 16 SIMD groups, 512 threads: half the registers per thread |
| **M4** | 8 queries per SIMD group (1 row tile), 32 SIMD groups, 1024 threads |
| **M5** | M3's layout, softmax done in registers on the score tiles (MLX's tile layout; a row's max and sum are two lane shuffles); the weights feed P V straight from registers and the output goes straight to memory: no scratch round trip |
| **M6** | M5 with fast math (`#pragma METAL fp math_mode(fast)`) |
| **M7** | M5 with the matrix inputs (Q, K, V and the weights) in the model's precision: fp16 in the fp16 model, so tile loads are halved; scores and outputs still accumulate in fp32. In the fp32 model it is M5 |

## 4. The kernels alone

One shifted layer of the O1–O10 model on the benchmark tile, fp16 ([`src/fast/bench_kernel.py`](../../src/fast/bench_kernel.py)):
every variant is timed once per round, in turn, 30 rounds, and the median reported. Variants marked "without" switch that part off
at compile time: their output is wrong, and they only show what the part costs. The numbers are from two runs that
agreed within 0.2 ms; raw numbers in the
[measurements](../measurements/apple-m4-pro-macbook-pro.md#window-attention-kernels-alone-k1-and-k1m1-to-k1m7-second-session).

| Kernel | Time | Without Q Kᵀ | Without P V | Without softmax | Without all three | Threadgroup memory |
|---|---:|---:|---:|---:|---:|---:|
| O9 path (what O1–O10 runs) | 46.1 ms | | | | | |
| **K1** | **18.0 ms** | 12.1 ms | 16.8 ms | 17.4 ms | 2.7 ms | 12.8 KB |
| M1 | 66.4 ms | 20.9 ms | 70.0 ms | 63.8 ms | 25.1 ms | 26.4 KB |
| M2 | 66.8 ms | | | | | 26.4 KB |
| M3 | 25.7 ms | 21.3 ms | 19.5 ms | 21.3 ms | 11.5 ms | 26.4 KB |
| M4 | 25.2 ms | | | | | 26.4 KB |
| M5 | 27.5 ms | | | | | 17.2 KB |
| M6 | 27.5 ms | | | | | 17.2 KB |
| **M7** | **17.7 ms** | | | | | 10.5 KB |

**The matrix versions' times depend on what else runs.** An earlier session, the same kernels but without K1's "without" variants
and M7 in the rounds, gave M1 61.3 ms, M3 25.6 ms, M5 23.8 ms and "M3 without all three" 8.6 ms; K1 was 18.0 ms in both. The order
of the versions is the same in both sessions; their gaps to K1 are not exact to better than about 15%.

**Raw arithmetic rate** of this GPU ([`src/fast/bench_rate.py`](../../src/fast/bench_rate.py): kernels doing nothing but 8 × 8 matrix
multiplies, or nothing but ordinary multiply-adds, 8 independent accumulators per thread; two runs, identical):

| Instruction | fp32 | fp16 | fp16 in, fp32 accumulate |
|---|---:|---:|---:|
| 8 × 8 SIMD-group matrix multiply (`simdgroup_matrix`) | 7.75 TFLOPS | 7.89 TFLOPS | 7.75 TFLOPS |
| Ordinary fused multiply-add | 6.72 TFLOPS | 7.44 TFLOPS | |

## 5. What the versions show

- **The matrix instructions are not a faster engine on this GPU.** At most 1.15× the rate of ordinary multiply-adds in fp32 and
  1.06× in fp16, and the same in fp16 as in fp32. Unlike NVIDIA's tensor cores, they save operand reads, not arithmetic time. So the
  expectation that K1.M would be much faster than K1 was wrong from the start.
- **M1 was slow because of registers.** Switching off Q Kᵀ saved 45 of 66 ms, but that also lets the compiler drop Q's 20 tiles from
  registers; storing the keys transposed (M2) changed nothing. Halving the queries per SIMD group (M3) took it from 66 to 26 ms. Each
  lane held 20 Q tiles and 20 output tiles (80 floats) plus scores, which very likely spilled. Halving again (M4) gained nothing.
  That "without P V" is slower than M1 fits the same picture: the compiler's register allocation, not the work removed, decides.
- **After that, the matrix versions lost on moving data, not on arithmetic.** With the three computing parts switched off, K1
  takes 2.7 ms and M3 11.5 ms. What remains is loading Q, K and V into threadgroup memory and writing the output: M3 stages fp32
  tiles padded to 40 channels in blocks of 16 keys (16 blocks, each with barriers), loads Q through a scratch buffer, and writes the
  output through it; K1 stages 35 channels in blocks of 32 and keeps Q in registers.
- **Halving that data won it back.** M7, M5 with the matrix inputs in fp16, cuts threadgroup memory from 17.2 to 10.5 KB and halves every
  tile load, and runs in 17.7 ms against M5's 27.5 ms: slightly faster than K1 (18.0 ms). In the whole model, it ties K1 (section 9).
- **K1's own split:** of its 18.0 ms, 2.7 ms is loading and writing, and its score loop is the largest part (switching it off saves
  6 ms). It reaches 2.4 TFLOPS, a third of the multiply-add rate. Section 11 tests whether threadgroup-memory reads limit it: they
  do not; registers are the likely limit. The three parts' costs do not add up (6.0 + 1.2 +
  0.6 ms against 15.4 ms for all three): the GPU overlaps them, so taking one away mostly lets another take its place.
- **Fast math (M6) changes nothing:** the exponentials are not the bottleneck.

## 6. Padding

Padding to 40 channels is needed only for the 8 × 8 tiles: 35 is not a multiple of 8. It adds 14% to the matrix work and is
done in threadgroup memory, with no copy in GPU memory. K1 does not pad. (O9's padding to 64, for PyTorch's attention, adds 83% and
copies.)

Every M version pads in the same places and does the same matrix work: Q Kᵀ is 256 queries × 256 keys × 40 channels instead of
35, and P V produces 40 channels instead of 35, so 5.24 million multiply-adds per window and head instead of 4.59 million (14%).
The 256 queries and 256 keys are multiples of 8 and need none. The versions only split the same tile products and tile loads
differently: 8 SIMD groups × 4 row tiles (M1, M2), 16 × 2 (M3, M5, M6) or 32 × 1 (M4). They differ outside the matrix work: in
M1 to M4 one lane per query row does the softmax, so with 16 rows per SIMD group (M3) half the lanes sit idle there, and with 8
(M4) three quarters; in M5 and M6 every lane takes 4 elements of a row.

## 7. Memory movement

Per window and head, the same for K1 and every M version: Q, K and V are read once from GPU memory,
3 × 256 × 35 numbers, 53.8 KB in fp16, and the output written once, 17.9 KB. Per layer, 4,704 windows × heads move 337 MB, which
at the measured 202 GB/s takes about 1.7 ms: 10% of K1's 18 ms, so none of these kernels is limited by GPU memory. Each pixel's
row of 630 numbers is read by 6 threadgroups, one per head, 70 contiguous bytes each. What differs is on-chip: K1 reads each key
and value from threadgroup memory as one broadcast per SIMD group; M1 to M4 also write every block of scores (16 × 32 floats per
SIMD group) to threadgroup memory and read them back twice; M5 keeps them in registers. The arithmetic is 43 GFLOP per layer
(K1 reaches 2.4 TFLOPS); padding makes it 49 GFLOP for the M versions.

## 8. Compiler

`torch.mps.compile_shader` passes the source to Apple's Metal compiler at run time, Metal language 4.0, **without
fast math** (`__FAST_MATH__` undefined, 0/0 gives NaN); it takes no compiler options. Fast math can be switched on in the source
with `#pragma METAL fp math_mode(fast)` (M6), which needs the code to avoid infinities. Apple publishes no tool to read the
compiled GPU code or its register use without Xcode, which the MacBook does not have; the register explanation above comes from the
measurements, not from the compiled code. With fixed loop lengths (35 channels, 32 keys), the compiler can unroll the inner loops and
keep the per-thread arrays in registers; whether it does could not be checked.

## 9. Whole model

Paired runs, as in [optimizations.md](optimizations.md#how-performance-is-measured). The cumulative before row is O1–O10 with K1,
which K1.Mn replaces.

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro, M1 | before | 14.862 s | 14.862 s | 4.681 s | 4.681 s | 65.1 dB | 28.59 dB |
| | after | 13.951 s | 13.961 s | 6.129 s | 6.130 s | 65.1 dB | 28.60 dB |
| M4 Pro MacBook Pro, M5 | before | 14.940 s | 15.043 s | 4.690 s | 4.694 s | 65.1 dB | 28.59 dB |
| | after | 13.032 s | 13.061 s | 4.898 s | 4.900 s | 65.1 dB | 28.59 dB |
| M4 Pro MacBook Pro, M7 | before | 14.930 s | 14.932 s | 4.683 s | 4.690 s | 65.1 dB | 28.59 dB |
| | after | 12.981 s | 12.986 s | 4.679 s | 4.680 s | 65.1 dB | 28.59 dB |
| RTX 2080 Ti | | Metal only (Apple matrix instructions): not ported | | | | | |

**M7: on top of O1–O10 and K1, the same time as K1 (4.680 against 4.683–4.690 s); alone 1.15× faster, as M5, because in the fp32 model it is M5.** M5: alone 1.15× faster (K1: 1.19×); on top of O1–O10 and K1, 1.04× slower. M1: alone 1.07× faster; stacked, 1.31× slower.
GPU memory: 9.7 GiB alone, 5.2 GiB stacked, as K1.

## 10. Tests and quality

[`tests/test_kernels.py`](../../tests/test_kernels.py) checks K1, every K1.M version and O9/O10's
padded attention against a float64 reference built from the official code (official `WindowAttention`, rolls, partition, mask):
random inputs, large scores, 2 × 2 to 3 × 2 and 2 × 4 windows (non-square), batch 1 and 2, with and without the shift, a non-contiguous input,
fp32 and fp16, and all versions against each other. A kernel passes if its fp32 error is below 1e-5 of the output's peak and its
error is no more than twice PyTorch's own at the same precision. Exactly equal bits are not possible: every version, and PyTorch
itself, adds in a different order. Measured errors (output peak 1.9): K1 2.3e-6 fp32 and 1.2e-3 fp16; every M version 1.4e-6 to
1.5e-6 fp32 and 7.5e-4 fp16; PyTorch's official path 1.1e-6 fp32 and 2.6e-3 fp16. Deliberately broken kernels (mask missing, bias
of the wrong head, scale off by 1%) fail it. Per layer on real inputs ([`tests/test_layers.py`](../../tests/test_layers.py)):
128–130 dB SNR in fp32 for every version. Whole model: 140.8 dB alone, 65.1 dB stacked.

K1 itself: 128 dB SNR in fp32 per layer; whole model alone 140.8 dB against the baseline on the tile (144.0 dB on the parrot);
on a 97 × 121 image and a batch of 2, 139–142 dB alone when K1 was added, and 66–67 dB stacked
([`tests/test_model.py`](../../tests/test_model.py) now checks the stacks, not K1 alone).

## 11. K1.Q: more queries per thread

**Pipelining first:** K1 does not overlap loading and computing within a threadgroup. For each block of 32 keys all 256 threads
pass a barrier, load the block into threadgroup memory, pass a second barrier, then compute; there is no double buffering. The only
overlap is between threadgroups on the same GPU core, as many as fit (12.8 KB of threadgroup memory allows two; register use, which
cannot be read without Xcode, may allow fewer).

**The question:** each multiply-add in K1 reads one number from threadgroup memory, and each thread uses each number once. If those
reads limited K1, a thread handling 2 or 4 queries would use each read 2 or 4 times and run faster, without matrix instructions.

| Variant (kernel alone, one layer, fp16) | Time |
|---|---:|
| **K1**: 1 query per thread, 256 threads, key blocks of 32 | **18.0 ms** |
| K1.Q2h: 2 queries per thread, written in K1's style (separate arrays per query), 128 threads, key blocks of 32 / 16 / 8 | 49.2 / 70.1 / 60.8 ms |
| K1.Q1: K1's work in a general rewrite with 2-D arrays (`q[QPT][35]` and so on) | 34.4 ms |
| K1.Q2: the rewrite with 2 queries per thread, key blocks of 16 / 8 | 41.9 / 36.0 ms |
| K1.Q4: the rewrite with 4 queries per thread, key blocks of 8 / 4 | 261 / 311 ms |

**What it shows:**

- **Reads are not K1's limit.** Using each read twice made every version slower, not faster.
- **Registers are the likely limit.** Every variant that holds more per thread is much slower: two queries double the 70 numbers of
  state, plus a second set of scores; four collapse by more than 10×. K1, at about 100 floats per thread (35 query values,
  35 outputs, 32 scores), seems to be near what fits. This matches M1 (section 5), and that M7, whose data sits in fp16 matrices,
  is the only other version to reach K1. It is an inference: the register counts cannot be read without Xcode.
- **The code's shape alone matters.** K1.Q1 does exactly K1's work and takes 1.9× as long, apparently because the compiler stops
  keeping 2-D arrays in registers. (Writing K1.Q1 briefly replaced K1 itself and made it 34 ms; K1 was restored and re-measured at
  18.0 ms.)

All variants pass [`tests/test_kernels.py`](../../tests/test_kernels.py). Raw numbers:
[measurements](../measurements/apple-m4-pro-macbook-pro.md#window-attention-kernels-alone-k1q-variants).

## 12. K1.R: fewer registers

Section 11 points to registers as K1's limit, so these versions hold less per thread. Metal has no direct register limit like
CUDA's, so each version changes what the kernel keeps.

| Version | Change | Kernel alone |
|---|---|---:|
| K1 | | 18.05 ms |
| K1.R1 | `[[max_total_threads_per_threadgroup(256)]]`: the compiler otherwise plans for 1024 threads (the reported limit drops from 1024 to 256) | 17.72 ms |
| K1.R2 | No score array: each key is scored and folded into the outputs at once; outputs rescaled only when the row maximum rises | 25.41 ms |
| K1.R3 | The query kept unscaled in the model's precision (fp16: half the registers); the scale applied to each score | 17.68 ms |
| K1.R4 | R1 + R2 + R3 | 20.11 ms |
| **K1.R5** | **R1 + R3** | **17.71 ms** |

- **R1 and R3 each save about 2%; together, no more** (R5 17.71 ms). Both free registers; whatever the compiler does with the room,
  it gains once.
- **R2 is 41% slower.** Removing the score array means a branch and an exponential for every key, and the outputs updated one key
  at a time instead of 32 together; that costs more than the registers save.
- **In the whole model R5 is 0.2% faster than K1** (4.671–4.674 against 4.684–4.685 s, paired), as expected: window attention is
  about 0.85 s of the 4.68 s stack, and 2% of that is 0.02 s. K1 stays in the stack.

All versions pass [`tests/test_kernels.py`](../../tests/test_kernels.py) and the per-layer check (127.5 dB fp32, 73.6 dB
fp16, as K1). Raw numbers:
[measurements](../measurements/apple-m4-pro-macbook-pro.md#window-attention-kernels-alone-k1r-versions-and-k1r5-in-the-model).

## 13. Open questions

**Answered by three experiments** (sections 4 and 5): the 8 × 8 matrix instructions run at about the ordinary multiply-add rate on
this GPU, so there was little to gain from them; M1 lost to registers; the later versions lost to moving fp32 tiles through
threadgroup memory; with fp16 tiles, M7 matches K1.

**Still open:**

- What limits K1 at a third of the arithmetic rate. Not threadgroup-memory reads (section 11); register capacity is the likely
  answer, though freeing registers gained only 2% (section 12), which only the GPU's performance counters, through Xcode, could confirm.
- Why the matrix versions' times shift by up to 15% with which other kernels run in the same rounds, while K1's do not.
- Whether a matrix version can clearly beat K1. Next steps to try: Q loaded into fp16 registers without the scratch buffer, larger key
  blocks (fewer barriers), and V's 5 padding columns skipped. Window attention is about 0.85 s of the stack, so that is the most
  left to win there.
