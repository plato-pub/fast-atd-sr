# Optimizations

An index to the optimization steps: one section per technique, each with a short overview and a table of
measurements before and after, one row per machine.

## How performance is measured

**Image:** a 448 × 448 tile of the painting [`samples/knitter_input.png`](../../samples/knitter_input.png): rows 200–647,
columns 150–597. That is 200,704 input pixels, 784 windows of 16 × 16, enlarged ×4 to 1,792 × 1,792.

Unless a section says otherwise, times are for the whole model on this tile, model loading excluded: one warm-up run, then 5 timed
runs. The fastest and slowest are dropped, which removes a single disturbed run, and the tables show the fastest and slowest of the
middle 3 (all 5 are in the [measurements](../measurements/)). If the middle 3 differ by more than 1%, the whole run was disturbed:
it is rerun, not reported. The O2 section is the exception on the M4 Pro: 3 timed runs, none dropped. On the RTX 2080 Ti every
step, O1 and O2 included, was measured as pairs, as below.

From O3 on, each table comes from two paired measurements: the baseline against the optimization alone, and the stack without it
against the stack with it ([`src/fast/bench_pair.py`](../../src/fast/bench_pair.py)). Both models are built in one process and their
timed runs alternate, before, after, before, after, so that the machine speeding up or slowing down affects both sides alike. Timing
them in separate processes, minutes apart, drifted by up to 13%, more than most of these optimizations change. Because of that, a
before row is measured again in each pair and differs slightly from the same configuration in the previous section's after row.

Each optimization's table has two rows, before and after, and these columns:

- **Min, Max:** this optimization alone on the baseline (the before row is the baseline itself), which shows what it does by
  itself.
- **Cumulative min, max:** this optimization stacked on all the earlier ones (the before row is the stack without it), which
  shows what it adds to the stack.
- **vs baseline, vs original:** the quality of the cumulative stack, as below. When the optimization alone differs, the text says so.

Quality is two PSNR numbers:

- **vs baseline:** PSNR against the baseline's fp32 output on this tile, with the category sort order forced to the baseline's
  ([why](../learning/atd-reading-notes.md#5-numerical-behaviour)). Is it still the same model? It must reach 90 dB in fp32 and
  55 dB in fp16. In 8-bit brightness steps, 90 dB is an RMS error of 0.008 of a step: rounding noise from adding in a different
  order clears it, while a real bug such as a wrong mask or index falls far below. 55 dB is 0.45 of a step, which leaves room for
  fp16's three significant digits across 36 layers, yet after rounding to 8 bits almost every pixel still matches the baseline.
  Both are averages, so a few pixels can still differ by one step.
- **vs original:** PSNR against the original photo on the parrot ([`samples/k23_clean_input.png`](../../samples/k23_clean_input.png)
  → [`k23_original.png`](../../samples/k23_original.png)), the only sample with an original, with the sort running freely as for a
  user. Is the image as good? It does not depend on speed, so for the M4 Pro rows up to K3 it was measured on a Mac mini running the
  same code, and from K4 on the MacBook; the RTX 2080 Ti rows were measured on the server ([`src/fast/check.py`](../../src/fast/check.py)).

**Hardware:**

| Machine | GPU | Spec |
|---|---|---|
| MacBook Pro, Apple M4 Pro (the benchmark machine for Metal) | 20-core Apple GPU, 48 GB unified memory | [apple-m4-pro-macbook-pro-spec.md](../hardware/apple-m4-pro-macbook-pro-spec.md) |
| Home GPU server (the benchmark machine for CUDA) | NVIDIA RTX 2080 Ti, 11 GB (Turing) | [gpu-server-spec.md](../hardware/gpu-server-spec.md) |

Raw numbers for each machine are in [measurements/](../measurements/).

## Baseline

The official ATD v1 code ([`src/official/atd_arch.py`](../../src/official/atd_arch.py), commit `d25fd84`, changed only in its
imports), with the official ×4 settings, in fp32. Plain fp16 does not run: the fp32 shift mask makes one matrix multiply mix fp32
and fp16 ([details](../measurements/apple-m4-pro-macbook-pro.md#tile-official-code-the-baseline-for-the-redo)).

| Hardware | Min | Max | vs baseline | vs original |
|---|---:|---:|---:|---:|
| M4 Pro MacBook Pro | 14.837 s | 14.844 s | identical | 28.58 dB |
| RTX 2080 Ti | 6.375 s | 6.382 s | identical | 28.58 dB |

On the RTX 2080 Ti the same code takes 6.38 s, of three fresh processes agreeing within 0.6%, with a peak of 6.3 GiB of GPU
memory reserved by PyTorch ([details](../measurements/nvidia-rtx-2080-ti.md#tile-official-code-the-baseline)).

## O1. Half precision (fp16), with an fp32 island

Run the model in fp16 instead of fp32, which halves the memory every step reads and writes. Three things keep it working: the
last block's 3×3 convolution, its residual add and the final LayerNorm stay fp32, because that convolution's output reaches about
1.6e6, beyond fp16's limit of 65,504; and the shift mask is cast to fp16, or it turns the attention scores back into fp32. Code:
the `'O1'` branches in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py) and `build()` in
[`src/fast/common.py`](../../src/fast/common.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.814 s | 14.827 s | 14.814 s | 14.827 s | identical | 28.58 dB |
| | **after** | **12.322 s** | **12.434 s** | **12.322 s** | **12.434 s** | 65.1 dB | 28.56 dB |
| RTX 2080 Ti | before | 6.376 s | 6.395 s | 6.376 s | 6.395 s | identical | 28.58 dB |
| | **after** | **4.196 s** | **4.208 s** | **4.196 s** | **4.208 s** | 64.9 dB | 28.57 dB |

O1 is the first optimization, so its cumulative columns are the same as its own.

**1.52× faster** on the RTX 2080 Ti (6.38 → 4.20 s, paired ratio 0.659). Peak GPU memory reserved by PyTorch falls from 6.3 to
3.2 GiB. The tile scores 64.9 dB against the baseline there, against 65.1 dB on the M4 Pro: the two GPUs round differently.

**1.2× faster** on the M4 Pro (minimums: 14.81 → 12.32 s). GPU memory held by the driver falls from 10.0 to 5.3 GiB.

**Quality:** 65.1 dB against the baseline on the tile, above the 55 dB bar for fp16 (68.5 dB on the parrot). Against the original
photo, 28.56 dB instead of 28.58 dB: 0.02 dB lower, which is fp16 rounding. Every matrix multiply and convolution runs in fp16
except the one fp32 convolution.

## O2. Category gather with `index_select`

Category attention sorts Q, K and V into category order before attending. The official code does this with `torch.gather` and an
index expanded to all 630 channels of every pixel, which on the Apple GPU is far slower than gathering whole rows with
`index_select`. Exact: the output is bit-identical. Code: the `'O2'` branch in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.819 s | 14.831 s | 12.427 s | 12.467 s | 65.1 dB | 28.56 dB |
| | **after** | **11.683 s** | **11.776 s** | **9.471 s** | **9.494 s** | 65.1 dB | 28.56 dB |
| RTX 2080 Ti | before | 6.405 s | 6.409 s | 4.188 s | 4.195 s | 64.9 dB | 28.57 dB |
| | **after** | **6.390 s** | **6.398 s** | **4.179 s** | **4.206 s** | 64.9 dB | 28.57 dB |

**1.27× faster alone** (14.82 → 11.68 s) and **1.31× on top of O1** (12.43 → 9.47 s). The stack so far is 1.56× faster than the
baseline. On the RTX 2080 Ti it makes **no measurable difference**, alone or on top of O1 (ratios 0.998 and 1.000): CUDA's
`torch.gather` with an expanded index is already as fast as `index_select`.

**Quality:** O2 alone is bit-identical to the baseline, so the stack's quality is O1's.

## O3. Category scatter with `index_copy_`

After category attention, each pixel's result must go back to its place in the image. The official code builds the inverse
of the sort order (`index_reverse`) and gathers with it, expanded to every channel as in O2. O3 writes each row straight to its
place with `index_copy_`, so neither the inverse order nor the expanded index is needed. Exact: the output is bit-identical. Code: the `'O3'` branch in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.835 s | 14.910 s | 9.314 s | 9.320 s | 65.1 dB | 28.56 dB |
| | **after** | **13.837 s** | **13.914 s** | **8.309 s** | **8.321 s** | 65.1 dB | 28.56 dB |
| RTX 2080 Ti | before | 6.396 s | 6.406 s | 4.177 s | 4.194 s | 64.9 dB | 28.57 dB |
| | **after** | **6.386 s** | **6.391 s** | **4.181 s** | **4.190 s** | 64.9 dB | 28.57 dB |

**Alone: 1.07× faster; on top of O1–O2: 1.12× faster** (ratio of medians, each measured as a pair). On the RTX 2080 Ti: no
measurable change (0.998 alone, 1.000 stacked), as for O2.

**Quality:** the stack's, unchanged by O3 beyond rounding.

## O4. Drop the empty padding copy

Category attention pads the sorted pixels to a multiple of the group size (256) with `torch.cat`. On this tile, and on any
image whose padded size is a multiple of 16 × 16, the padding is empty, but `torch.cat` still copies all of Q, K and V. O4 skips the
copy when there is nothing to pad. Exact: bit-identical. Code: the `'O4'` branch in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.981 s | 15.107 s | 8.374 s | 8.387 s | 65.1 dB | 28.56 dB |
| | **after** | **14.848 s** | **14.957 s** | **8.309 s** | **8.340 s** | 65.1 dB | 28.56 dB |
| RTX 2080 Ti | before | 6.398 s | 6.415 s | 4.172 s | 4.188 s | 64.9 dB | 28.57 dB |
| | **after** | **6.324 s** | **6.329 s** | **4.145 s** | **4.151 s** | 64.9 dB | 28.57 dB |

**Alone and on top of O1–O3: no measurable change** (ratios of medians 0.985 and 0.993, within the noise of paired runs: the first O4-alone pair gave 0.998). On the RTX 2080 Ti:
0.988 alone and 0.991 stacked, under the 1.5% bar.

**Quality:** the stack's, unchanged by O4 beyond rounding.

## O5. Contiguous tokens after each block

Each block ends with a 3 × 3 convolution, and `patch_embed` turns its output back into tokens as a transposed view, channels
first. The residual add keeps that layout, so the next block's six layers all read and write tokens with a stride of one pixel per
channel step, which is slow for every elementwise add and LayerNorm. O5 copies the convolution output into the normal layout once.
Exact up to rounding (141.9 dB against the baseline alone): the additions happen in a different memory order. Code: the `'O5'` branches in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.994 s | 15.044 s | 8.249 s | 8.287 s | 65.1 dB | 28.56 dB |
| | **after** | **13.875 s** | **14.010 s** | **7.160 s** | **7.213 s** | 65.1 dB | 28.56 dB |
| RTX 2080 Ti | before | 6.401 s | 6.412 s | 4.136 s | 4.149 s | 64.9 dB | 28.57 dB |
| | **after** | **5.038 s** | **5.046 s** | **3.211 s** | **3.226 s** | 64.9 dB | 28.57 dB |

**Alone: 1.08× faster; on top of O1–O4: 1.15× faster** (ratio of medians, each measured as a pair). On the RTX 2080 Ti:
**1.27× alone and 1.29× on top of O1–O4** (0.787 and 0.775), the third-largest there, after fp16 and O7.

**Quality:** the stack's, unchanged by O5 beyond rounding.

## O6. Shift mask built once, on the GPU

The shifted-window mask is rebuilt on the CPU and copied to the GPU on every call. O6 builds it on the GPU and keeps it for
the image size. Exact: bit-identical. Code: the `'O6'` branches in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 15.003 s | 15.081 s | 7.145 s | 7.158 s | 65.1 dB | 28.56 dB |
| | **after** | **15.021 s** | **15.079 s** | **7.113 s** | **7.121 s** | 65.1 dB | 28.56 dB |
| RTX 2080 Ti | before | 6.406 s | 6.411 s | 3.212 s | 3.222 s | 64.9 dB | 28.57 dB |
| | **after** | **6.278 s** | **6.281 s** | **3.091 s** | **3.102 s** | 64.9 dB | 28.57 dB |

**Alone: no measurable change; on top of O1–O5: no measurable change** (ratio of medians, each measured as a pair). On the
RTX 2080 Ti it does count: **1.02× alone and 1.04× on top of O1–O5** (0.980 and 0.964), probably because each copy of the
mask from CPU memory makes the CPU wait, which leaves the GPU short of queued work once the stack is fast.

**Quality:** the stack's, unchanged by O6 beyond rounding.

## O7. FFN without transposes

The FFN's depthwise convolution needs channels first, so the official code transposes the hidden tokens to channels first
and back, copying a tensor twice the width of the model each time. O7 makes `fc1` write channels first directly (one matrix
multiply with the operands swapped), runs the convolution on it, and lets `fc2` read that layout. Exact: bit-identical. Code: the `'O7'` branch in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.840 s | 14.857 s | 7.139 s | 7.193 s | 65.1 dB | 28.56 dB |
| | **after** | **14.259 s** | **14.277 s** | **6.944 s** | **6.995 s** | 65.1 dB | 28.56 dB |
| RTX 2080 Ti | before | 6.404 s | 6.411 s | 3.090 s | 3.095 s | 64.9 dB | 28.57 dB |
| | **after** | **5.080 s** | **5.083 s** | **2.236 s** | **2.246 s** | 64.9 dB | 28.57 dB |

**Alone: 1.04× faster; on top of O1–O6: 1.02× faster** (ratio of medians, each measured as a pair). On the RTX 2080 Ti:
**1.26× alone and 1.38× on top of O1–O6** (0.793 and 0.724), the largest step there after fp16 (1.52×).

**Quality:** the stack's, unchanged by O7 beyond rounding.

## O8. Window bias and mask added in place

Window attention adds the position bias and then the shift mask to the scores, each time making a new full-size score
tensor. O8 adds both in place. Exact: bit-identical. Code: the `'O8'` branch in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.898 s | 14.920 s | 6.923 s | 6.961 s | 65.1 dB | 28.56 dB |
| | **after** | **14.850 s** | **14.978 s** | **6.909 s** | **6.916 s** | 65.1 dB | 28.56 dB |
| RTX 2080 Ti | before | 6.409 s | 6.414 s | 2.229 s | 2.243 s | 64.9 dB | 28.57 dB |
| | **after** | **6.349 s** | **6.357 s** | **2.243 s** | **2.251 s** | 64.9 dB | 28.57 dB |

**Alone: no measurable change; on top of O1–O7: no measurable change** (ratio of medians, each measured as a pair). The same
on the RTX 2080 Ti (0.990 alone, 1.003 stacked).

**Quality:** the stack's, unchanged by O8 beyond rounding.

## O9. Window attention through `scaled_dot_product_attention`

Window attention computed by hand (`q @ kᵀ`, add bias and mask, softmax, `@ v`) writes the 256 × 256 score matrix of every
window and head to memory and reads it back several times. PyTorch's `F.scaled_dot_product_attention` does it in one fused kernel.
That kernel is not built for heads of 35 channels, so each head is zero-padded to 64 by copying into a zero buffer that is made once
and reused; the zeros change neither the scores nor the kept outputs. The bias and mask go in as one additive mask. Exact up to
rounding (141.0 dB alone). O9 replaces the code O8 changes, so in the stack O8 no longer runs and O9's gain is net of O8's. Code: the `'O9'` branches in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.874 s | 14.969 s | 6.912 s | 6.919 s | 65.1 dB | 28.56 dB |
| | **after** | **13.886 s** | **13.968 s** | **5.750 s** | **5.757 s** | 65.1 dB | 28.55 dB |
| RTX 2080 Ti | before | 6.414 s | 6.417 s | 2.237 s | 2.245 s | 64.9 dB | 28.57 dB |
| | **after** | **6.348 s** | **6.366 s** | **2.123 s** | **2.131 s** | 64.9 dB | 28.59 dB |

**Alone: 1.07× faster; on top of O1–O8: 1.20× faster** (ratio of medians, each measured as a pair). GPU memory held by the driver: 11.9 GiB alone (baseline 10.0), 6.3 GiB in the stack (before 5.3). The extra is the combined bias and mask, one full-size tensor per shifted layer, and the zero buffers.

On the RTX 2080 Ti: 1.01× alone and **1.06× on top of O1–O8** (0.992 and 0.947). SM 7.5 has no flash attention, so the call
runs PyTorch's memory-efficient kernel. Peak memory reserved: 3.8 GiB in the stack (before 3.2). That kernel needs heads of a
multiple of 8 channels, not 64, so [O9-C](#o9-c-window-attention-heads-padded-to-40) pads them to 40 instead.

**Quality:** the stack's, unchanged by O9 beyond rounding. The 28.55 dB is category flips from rounding, ±0.02 dB, not an effect of O9.

## O10. Category attention through `scaled_dot_product_attention`

The same for category attention: groups of 256 sorted pixels, no bias or mask, and the learned scale passed as a number,
read from the GPU once rather than on every call. Exact up to rounding (141.0 dB alone). Code: the `'O10'` branches in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.837 s | 14.853 s | 5.760 s | 5.775 s | 65.1 dB | 28.55 dB |
| | **after** | **14.399 s** | **14.487 s** | **5.337 s** | **5.347 s** | 65.1 dB | 28.57 dB |
| RTX 2080 Ti | before | 6.404 s | 6.423 s | 2.117 s | 2.126 s | 64.9 dB | 28.59 dB |
| | **after** | **6.307 s** | **6.322 s** | **1.955 s** | **1.959 s** | 64.9 dB | 28.58 dB |

**Alone: 1.03× faster; on top of O1–O9: 1.08× faster** (ratio of medians, each measured as a pair). GPU memory held by the driver: 11.7 GiB alone (baseline 10.0), 6.7 GiB in the stack (before 6.3). The extra is the zero buffers for the padded heads.

On the RTX 2080 Ti: 1.02× alone and **1.09× on top of O1–O9** (0.985 and 0.921); peak memory reserved 4.1 GiB in the stack.
Its CUDA variant, with heads padded to 40, is [O10-C](#o10-c-category-attention-heads-padded-to-40).

**Quality:** the stack's, unchanged by O10 beyond rounding. The 28.57 dB is category flips from rounding, ±0.02 dB, not an effect of O10.

## K1. Fused window attention

A new Metal kernel ([`src/fast/kernels.py`](../../src/fast/kernels.py), run from PyTorch) that does the whole of window attention
in one pass: it reads each pixel at its place in the image, so the shift, the window partition and their copies disappear, and
computes the position bias and the mask inside, so neither full-size tensor exists. Plain arithmetic, one query per thread, no
padding. When on, K1 replaces O6, O8 and O9, so its cumulative gain is net of losing theirs (mostly O9's). Design, findings and
tests: [k1-window-attention.md](k1-window-attention.md).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.835 s | 14.864 s | 5.301 s | 5.308 s | 65.1 dB | 28.57 dB |
| | **after** | **12.485 s** | **12.522 s** | **4.675 s** | **4.676 s** | 65.1 dB | 28.59 dB |
| RTX 2080 Ti | | Metal only: its CUDA version is [K1-C](#k1-c-fused-window-attention-cuda) | | | | | |

**Alone: 1.19× faster; on top of O1–O10: 1.13× faster.** Window attention took about 1.48 s of the O1–O10 stack; K1 brings it to
about 0.85 s. GPU memory: 9.7 GiB alone, 5.2 GiB in the stack (before 6.7). **Quality:** exact up to rounding, 140.8 dB alone
against the baseline; the 28.59 dB is category flips from rounding.

## K1.M. Fused window attention with matrix instructions, versions M1 to M7

K1 with its two matrix multiplies done by Metal's 8 × 8 SIMD-group matrix instructions, heads padded to 40. Flag `K1.Mn` selects
version n. The versions, the experiments, the padding, memory movement, compiler settings, tests and open questions are in
[k1-window-attention.md](k1-window-attention.md#3-k1m-the-versions).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro, M1 | before | 14.862 s | 14.862 s | 4.681 s | 4.681 s | 65.1 dB | 28.59 dB |
| | after | 13.951 s | 13.961 s | 6.129 s | 6.130 s | 65.1 dB | 28.60 dB |
| M4 Pro MacBook Pro, M5 | before | 14.940 s | 15.043 s | 4.690 s | 4.694 s | 65.1 dB | 28.59 dB |
| | after | 13.032 s | 13.061 s | 4.898 s | 4.900 s | 65.1 dB | 28.59 dB |
| M4 Pro MacBook Pro, M7 | before | 14.930 s | 14.932 s | 4.683 s | 4.690 s | 65.1 dB | 28.59 dB |
| | **after** | **12.981 s** | **12.986 s** | **4.679 s** | **4.680 s** | 65.1 dB | 28.59 dB |
| RTX 2080 Ti | | Metal only (Apple matrix instructions): not ported | | | | | |

**M7, the best version, ties K1 in the stack** (4.680 against 4.683–4.690 s) and is slightly faster as a kernel alone (17.7 against
18.0 ms). Three findings got there: on this GPU the matrix instructions run at about the rate of ordinary multiply-adds (7.75–7.89
against 6.72–7.44 TFLOPS), so they were never going to be much faster; M1 lost to register pressure (66 ms as a kernel); and the
next versions lost to moving fp32 tiles through threadgroup memory, which M7's fp16 tiles halve. Same quality as K1. K1 stays in
the stack, as M7 does not beat it.

## K1.R. Fused window attention with fewer registers, versions R1 to R5

K1 changed to use fewer registers per thread, since registers look like what limits it. Flag `K1.Rn` selects version n: R1
tells the compiler the threadgroup size (256 threads), R2 drops the array of 32 scores, R3 keeps the query in fp16, R4 is R1 + R2
+ R3, and R5 is R1 + R3. The versions and their kernel times are in
[k1-window-attention.md](k1-window-attention.md#12-k1r-fewer-registers).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro, R5 | before | 14.932 s | 15.018 s | 4.684 s | 4.685 s | 65.1 dB | 28.59 dB |
| | after | 12.835 s | 12.901 s | 4.671 s | 4.674 s | 65.1 dB | 28.57 dB |
| RTX 2080 Ti | | Metal only: not ported, as no version beat K1 | | | | | |

R5, the best version, is 2% faster than K1 as a kernel (17.7 against 18.0 ms), but only 0.2% faster in the stack, below the 1.5%
the chart counts as a step forward. Same quality as K1 (140.8 dB alone on the tile). K1 stays in the stack.

## K2. Fused category attention

The other attention in each layer, in one Metal kernel. What O1 to O10 run for it is a gather into category order (O2), a
padding copy (O4 skips it when empty), a copy into 64-wide zero-padded heads, PyTorch's fused attention (O10), a slice and a
scatter back (O3). K2 is K1's attention core without position bias or mask: each thread reads its pixel through the sort
indices and writes its output straight back to that pixel's place, so all of those copies go and no head is padded. When the
pixel count is not a multiple of 256, the last group is padded as the official code does, with the last rows in reverse order,
and those rows' outputs are not written. The argmax, the sort and the output projection stay in PyTorch. Code:
`CATEGORY_SRC` and `category_attention` in [`src/fast/kernels.py`](../../src/fast/kernels.py), the `'K2'` branch of `AC_MSA` in
[`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

**Prediction: faster, for the reasons K1 was.** Confirmed:

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.916 s | 14.980 s | 4.676 s | 4.680 s | 65.1 dB | 28.59 dB |
| | **after** | **9.290 s** | **9.324 s** | **4.421 s** | **4.423 s** | 65.1 dB | 28.57 dB |
| RTX 2080 Ti | | Metal only: its CUDA version is [K2-C](#k2-c-fused-category-attention-cuda) | | | | | |

- **Stacked: 1.06× faster** (4.421–4.423 against 4.676–4.680 s, paired).
- **The step alone,** on a real layer input ([`src/fast/bench_k2.py`](../../src/fast/bench_k2.py), argmax, sort and projection
  included in both): 30.2 ms for the O path, 23.0 ms for K2. Over the 36 layers that is 0.26 s, the whole-model gain.
- **Alone on the official code: 1.61× faster,** more than K1 alone (1.19×), because it also replaces the official code's
  expanded `torch.gather` and inverse-order gather, which O2 and O3 otherwise fix.
- **Memory:** 4.2 GiB for the stack against 5.2 GiB, without the zero-padded copies.
- **Quality:** the same as the stack without it (65.1 dB on the tile; 68.6 dB on the parrot), 140.8 dB alone on the tile. The
  unit tests compare it with the official `AC_MSA` in float64, including padded groups, batch 2 and the 97 × 121 size, and check
  that a scrambled order fails. Their fp32 bar grows with the learned scale (10–100 against window attention's 0.17), since
  rounding in a score grows with its size; PyTorch's own fp32 error grows the same way.

## K3. Fused dictionary attention scores

Dictionary attention compares each pixel with the layer's 128 dictionary tokens: a 20-channel query against 20-channel keys, both
normalised, each token's score multiplied by its learned scale, then a softmax. The official code makes a separate pass over the
pixels × 128 weights for the score matrix, the scaling and the softmax, plus one for normalising the queries, and AC_MSA makes
another for the argmax that gives each pixel its category. K3 does all of that in one Metal kernel: four threads per pixel,
32 tokens each, combining their maximum, sum and argmax by SIMD shuffles. It writes the weights once (the dictionary update
in 5 of every 6 layers needs them) and each pixel's category id, which goes to AC_MSA in place of its argmax. The keys are
only 128 rows, so their normalising and scaling stay in PyTorch, and so does the weighted sum of values, a plain matrix
multiply. Code: `DICT_SRC` and `dictionary_scores` in [`src/fast/kernels.py`](../../src/fast/kernels.py), the `'K3'`
branches of `ATD_CA`, `AC_MSA` and the layer in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.836 s | 14.882 s | 4.417 s | 4.420 s | 65.1 dB | 28.57 dB |
| | **after** | **14.583 s** | **14.656 s** | **4.185 s** | **4.185 s** | 65.1 dB | 28.59 dB |
| RTX 2080 Ti | | Metal only: its CUDA version is [K3-C](#k3-c-fused-dictionary-attention-scores-cuda) | | | | | |

- **Stacked: 1.06× faster** (4.185 against 4.417–4.420 s, paired).
- **The step alone** ([`src/fast/bench_k3.py`](../../src/fast/bench_k3.py), argmax included in both): 12.9 ms for the O path,
  6.4 ms with K3. The part K3 replaces goes from 9.65 ms to 2.95 ms; the weighted sum, about 3.5 ms, is unchanged. Over the
  36 layers that is 0.23 s, the whole-model gain.
- **Alone on the official code: 1.02× faster,** a smaller share of the slower fp32 model.
- **Quality:** 65.1 dB on the tile and 68.5 dB on the parrot stacked (68.6 dB without K3), 140.7 dB alone; 28.59 dB against the
  original photo (official 28.58 dB). K3 computes in fp32 and rounds the weights once, where the fp16 model rounds after each
  step, so near-ties between two categories can fall the other way: the category differs at 0.11% of pixels on the tile.
  The unit tests compare K3 with the official `ATD_CA` in float64 (weights, output and argmax, batch 2, scales outside the
  clamp, the 97 × 121 size) and require it to pick a different category than float64 no more often than PyTorch's own fp16
  computation does (at most twice as often, plus 2 pixels).
- **Fusing the weighted sum too** would save one read of the weights, about 0.3 ms a layer at best, since the weights must
  still be written for the dictionary update. Not tried.

## K4. Fused FFN middle

Each layer's FFN widens the 210 channels to 420 with `fc1`, applies GELU, adds a GELU'd 5 × 5 depthwise convolution of that
result to itself, and narrows back with `fc2`. With O7, PyTorch runs the middle (GELU, convolution with bias and GELU, add) as
separate passes over the 420-channel hidden image, which at 448 × 448 is 168 MB in fp16, each pass reading and writing it.
K4 does the middle in one Metal kernel. One threadgroup takes one channel of a block 16 pixels wide and 128 tall: it applies
the first GELU while copying the block and its 2-pixel border into threadgroup memory (zeros outside the image, which is the
convolution's padding). Each thread then computes 8 pixels down a column, sliding the 5 × 5 window in registers, and writes
each pixel once after the convolution, bias, second GELU and residual add. `fc1` and `fc2` stay matrix multiplies, writing
and reading the channels-first layout as in O7. Metal has no `erf`, so the kernel computes the exact GELU with its own
erf, with error below 1.2e-7. Code: `FFN_SRC` and `ffn_mid` in [`src/fast/kernels.py`](../../src/fast/kernels.py), the `'K4'`
branch of `ConvFFN` in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | before | 14.887 s | 14.933 s | 4.182 s | 4.185 s | 65.1 dB | 28.58 dB |
| | **after** | **13.911 s** | **13.960 s** | **4.051 s** | **4.052 s** | 65.1 dB | 28.57 dB |
| RTX 2080 Ti | | Metal only: its CUDA version is [K4-C](#k4-c-fused-ffn-middle-cuda) | | | | | |

- **Stacked: 1.03× faster** (4.051–4.052 against 4.182–4.185 s, paired; ratio 0.969).
- **The step alone** ([`src/fast/bench_k4.py`](../../src/fast/bench_k4.py), block 1, layer 1 of the tile, fp16): the middle
  takes 8.04 ms in PyTorch and 4.03 ms with K4; the whole FFN 25.3 ms and 21.3 ms. Over 36 layers that is 0.14 s, against
  0.13 s measured on the whole model. `fc1` (9.3 ms) and `fc2` (8.6 ms) are now most of the FFN.
- **Alone on the official code: 1.07× faster.**
- **Quality:** unchanged: 65.1 dB on the tile and 68.6 dB on the parrot stacked, 140.8 dB on the tile and 144.1 dB on the
  parrot alone; 28.57 dB against the original photo (official 28.58 dB). GPU memory unchanged at 4.2 GiB in the stack.
  The unit tests compare the whole FFN with the official `ConvFFN` in float64, and the fused middle alone, where `fc1` and
  `fc2`'s rounding cannot hide its errors. They cover batch 2, sizes that are not multiples of the block, inputs from 0.05
  to 10 (both GELU regions), and every K4 version. In fp32 its error equals PyTorch's; in fp16 it is lower (half to a third),
  because it rounds once where PyTorch rounds after each pass. Breaking it five ways fails the tests every time: wrapping
  instead of zero padding, no bias, no residual, the tanh approximation of GELU, or transposed taps.
- **Versions (K4.Vn),** the fused middle alone, same input:

  | Version | Change | Time |
  |---|---|---:|
  | O7 middle | PyTorch: GELU, convolution and GELU, add | 8.04 ms |
  | K4.V0 | 16 × 16 block, one pixel per thread | 8.76 ms |
  | K4.V1 | 2 pixels per thread | 4.84 ms |
  | K4.V2 | 4 pixels per thread | 4.17 ms |
  | **K4** (= K4.V3) | **8 pixels per thread** | **4.03 ms** |
  | K4.V8 | 14 pixels per thread | 3.96 ms |
  | K4.V6 | 16 pixels per thread | 4.65 ms |
  | K4.V4 | 8 pixels per thread, fast `exp` | 4.03 ms |

  The first version was slower than PyTorch. It moved about 430 MB in 8.8 ms, about 50 GB/s, so memory was not the limit:
  the work per pixel was. Each pixel read its 25 inputs from threadgroup memory, and the 2-pixel border was staged, with
  GELU applied, by every block it touches (1.56 GELUs per pixel on top of the second). Sliding the window down a column
  reads 5 new values per pixel instead of 25, and a taller block shares its border among more pixels. 8 rows is the
  default: 14 rows is 2% faster on this tile because 448 = 4 × 112, but it leaves rows idle on other sizes, and 16 rows
  is slower, probably because its 21 KB of threadgroup memory lets fewer threadgroups share a core. Fast `exp` changes nothing, so the precise one stays.

## CUDA variants

The steps above that only call PyTorch (O1 to O10) run unchanged on CUDA; their RTX 2080 Ti rows are in their sections. The
Metal kernels (K1 to K4) and the head width of O9 and O10 are specific to the Apple GPU, so each has a CUDA variant, named
with `-C`, measured on the RTX 2080 Ti in the same way and stacked in this order on O1 to O10. The CUDA kernels are in
[`src/fast/kernels_cuda.py`](../../src/fast/kernels_cuda.py), compiled on first use by `torch.utils.cpp_extension.load_inline`
(about 100 s, then cached), with the same signatures and results as their Metal originals, so the model's K branches only
choose the module. They pass the same unit tests as the Metal kernels, against the official code in float64
([`tests/`](../../tests/), which run whichever GPU is present), and breaking each kernel (no shift mask, wrong key head,
scores off by 1%, no bias, wrapping instead of zero padding) fails them every time. The steps alone were timed by
[`src/fast/bench_steps_cuda.py`](../../src/fast/bench_steps_cuda.py), on block 1 of the tile, fp16.

## O9-C. Window attention, heads padded to 40

O9 with each head zero-padded from 35 to 40 channels instead of 64. On SM 7.5, `scaled_dot_product_attention` runs PyTorch's
memory-efficient kernel, which needs a head width that is a multiple of 8; 64 was for the Apple GPU's fused kernel. Narrower
heads mean less to copy and less arithmetic on zeros. Unpadded 35-channel heads fall back to a path five times slower. O9
stays at 64 on the Apple GPU, where it was measured. Exact up to rounding (141.5 dB alone). Code: the `'O9-C'` branch of
`WindowAttention` (`sdpa_padded(..., width=40)`) in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | | CUDA only | | | | | |
| RTX 2080 Ti | before | 6.401 s | 6.409 s | 1.951 s | 1.959 s | 64.9 dB | 28.58 dB |
| | **after** | **6.216 s** | **6.221 s** | **1.912 s** | **1.915 s** | 64.9 dB | 28.58 dB |

- **Stacked: 1.02× faster** (1.912–1.915 against 1.951–1.959 s, paired; ratio 0.978).
- **Alone on the official code: 1.03× faster** (0.971).
- **The step alone:** window attention of one layer takes 19.89 ms with O9 and 18.63 ms with O9-C; the outputs are identical.
- **Quality:** unchanged: 64.9 dB on the tile stacked, 141.5 dB alone; 28.58 dB against the original photo.

## O10-C. Category attention, heads padded to 40

The same for category attention. Exact up to rounding (141.6 dB alone). Code: the `'O10-C'` branch of `AC_MSA` in
[`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | | CUDA only | | | | | |
| RTX 2080 Ti | before | 6.411 s | 6.423 s | 1.907 s | 1.915 s | 64.9 dB | 28.58 dB |
| | **after** | **6.188 s** | **6.206 s** | **1.866 s** | **1.872 s** | 64.9 dB | 28.58 dB |

- **Stacked: 1.02× faster** (1.866–1.872 against 1.907–1.915 s, paired; ratio 0.978).
- **Alone on the official code: 1.04× faster** (0.966).
- **The step alone:** category attention of one layer takes 9.76 ms with O10 and 8.47 ms with O10-C.
- **Quality:** unchanged: 64.9 dB on the tile stacked, 141.6 dB alone; 28.58 dB against the original photo. Peak memory
  reserved 3.7 GiB in the stack.

## K1-C. Fused window attention, CUDA

K1 as a CUDA kernel, with the same design: one block of 256 threads per window and head, one thread per query pixel. Q, K
and V are read straight from the `qkv` image at each pixel's shifted place, so neither the roll nor the window partition is
copied. The position bias and the shift mask are computed in the kernel, and keys and values are staged 32 at a time in
shared memory, with an online softmax in fp32. Code: `window_attention_k` in
[`src/fast/kernels_cuda.py`](../../src/fast/kernels_cuda.py), the `'K1-C'` branch of the layer in
[`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | | CUDA only | | | | | |
| RTX 2080 Ti | before | 6.388 s | 6.412 s | 1.860 s | 1.868 s | 64.9 dB | 28.58 dB |
| | **after** | **5.673 s** | **5.686 s** | **1.713 s** | **1.719 s** | 64.9 dB | 28.58 dB |

- **Stacked: 1.09× faster** (1.713–1.719 against 1.860–1.868 s, paired; ratio 0.920).
- **Alone on the official code: 1.12× faster** (0.889).
- **The step alone:** window attention of one layer, with its roll, partition and output projection, takes 18.63 ms with
  O9-C and 9.98 ms with K1-C. Over 36 layers that predicts 0.31 s, but the whole model gains 0.15 s. The gap was not
  investigated.
- **Quality:** unchanged: 64.9 dB on the tile stacked, 141.4 dB alone; 28.58 dB against the original photo. Peak memory
  reserved 3.5 GiB in the stack (before 3.7), as the combined bias-and-mask tensor and the padded copies are gone.

## K2-C. Fused category attention, CUDA

K2 as a CUDA kernel: the same core as K1-C, with pixels read and written through the category sort order, so the gather,
the padding copy, the padded heads and the scatter are all gone. A group's last, partial block is handled in the kernel.
Code: `category_attention_k` in [`src/fast/kernels_cuda.py`](../../src/fast/kernels_cuda.py), the `'K2-C'` branch of `AC_MSA`
in [`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | | CUDA only | | | | | |
| RTX 2080 Ti | before | 6.389 s | 6.401 s | 1.708 s | 1.716 s | 64.9 dB | 28.58 dB |
| | **after** | **5.798 s** | **5.807 s** | **1.705 s** | **1.714 s** | 64.9 dB | 28.60 dB |

- **Stacked: no measurable change** (1.705–1.714 against 1.708–1.716 s, paired; ratio 0.997).
- **Alone on the official code: 1.10× faster** (0.907): there it replaces the official gather, scatter and attention.
- **The step alone:** category attention of one layer takes 8.47 ms with O10-C and 8.41 ms with K2-C. On the M4 Pro, K2
  saved the gather and scatter and the padding to 64. On CUDA the gather and scatter were never slow (O2 and O3 changed
  nothing), and O10-C already pads only to 40, so little is left for the kernel to save.
- **Quality:** unchanged: 64.9 dB on the tile stacked, 141.4 dB alone; 28.60 dB against the original photo (rounding flips
  a few categories, ±0.02 dB).

## K3-C. Fused dictionary attention scores, CUDA

K3 as a CUDA kernel: it normalises each pixel's query, scores it against the 128 normalised dictionary tokens, applies the
per-token scale, the softmax and the argmax in one pass, and hands the category ids to category attention. Four threads
share a pixel and combine their partial sums with warp shuffles. Code: `dict_scores_k` in
[`src/fast/kernels_cuda.py`](../../src/fast/kernels_cuda.py), the `'K3-C'` branch of `ATD_CA` in
[`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | | CUDA only | | | | | |
| RTX 2080 Ti | before | 6.393 s | 6.413 s | 1.702 s | 1.713 s | 64.9 dB | 28.60 dB |
| | **after** | **6.349 s** | **6.378 s** | **1.690 s** | **1.698 s** | 64.9 dB | 28.60 dB |

- **Stacked: 1.01× faster, under the 1.5% bar** (1.690–1.698 against 1.702–1.713 s, paired; ratio 0.993).
- **Alone on the official code: no measurable change** (0.995).
- **The step alone:** 1.58 ms in PyTorch (with the argmax) and 1.14 ms with K3-C per layer. Over 36 layers that is 16 ms,
  about 1% of the stack, which matches the measured ratio. The step is too small on this GPU to count.
- **Quality:** unchanged: 64.9 dB on the tile stacked, 141.2 dB alone; 28.60 dB against the original photo.

## K4-C. Fused FFN middle, CUDA

K4 as a CUDA kernel: GELU, the 5 × 5 depthwise convolution with bias, GELU and the residual add in one pass over the hidden
image. Each block stages one channel's 16 × 128 tile and its 2-pixel border in shared memory, and each thread computes 8
pixels down a column, sliding the window in registers. It uses CUDA's `erff` for the exact GELU. `fc1` and `fc2` stay
matrix multiplies in the channels-first layout of O7. Code: `ffn_mid_k` in
[`src/fast/kernels_cuda.py`](../../src/fast/kernels_cuda.py), the `'K4-C'` branch of `ConvFFN` in
[`src/fast/atd_arch.py`](../../src/fast/atd_arch.py).

| Hardware | | Min | Max | Cumulative min | Cumulative max | vs baseline | vs original |
|---|---|---:|---:|---:|---:|---:|---:|
| M4 Pro MacBook Pro | | CUDA only | | | | | |
| RTX 2080 Ti | before | 6.387 s | 6.403 s | 1.688 s | 1.697 s | 64.9 dB | 28.60 dB |
| | **after** | **4.826 s** | **4.853 s** | **1.613 s** | **1.622 s** | 64.9 dB | 28.57 dB |

- **Stacked: 1.05× faster** (1.613–1.622 against 1.688–1.697 s, paired; ratio 0.956).
- **Alone on the official code: 1.32× faster** (0.755), most of which is the channels-first layout it shares with O7
  (O7 alone: 0.793).
- **The step alone:** the middle takes 3.90 ms in PyTorch and 1.69 ms with K4-C; the whole FFN 6.59 ms and 4.38 ms. Over 36
  layers that is 0.08 s, as measured on the whole model.
- **Quality:** unchanged: 64.9 dB on the tile stacked, 141.7 dB alone; 28.57 dB against the original photo. Peak memory
  reserved 3.1 GiB in the stack. On CUDA, the channels-first matrix multiplies of O7 round up to about 2.3× more than the
  official layout in fp32, as the library picks a different algorithm. K4-C's fp32 error equals that of O7, not that of
  the official layout. On CUDA the unit test's bar for the FFN is therefore twice the larger of the two PyTorch errors; on the
  Apple GPU it stays twice the official layout's.

## Where the stack stands

O1 to O10 together: **5.34 s against 14.84 s for the baseline, 2.78× faster** on the M4 Pro, at 65.1 dB against the baseline and
28.57 dB against the original photo (baseline 28.58 dB). O4, O6 and O8 made no measurable difference, alone or stacked. With K1:
4.68 s, 3.17× faster; with K1 and K2: 4.42 s, 3.36× faster; with K1, K2 and K3: 4.19 s, 3.55× faster; **with K1 to K4: 4.05 s, 3.66× faster**, using 4.2 GiB of GPU memory. No K1.M or K1.R version beats K1 by a measurable margin, so none is in that number.

The path to the best time, with the steps that did not help as detours
([charts/make_path_chart.py](charts/make_path_chart.py) draws it from the tables above; rerun it after adding a section):

![Path to the best time on the M4 Pro](charts/optimization-path.svg)

The milestones as a static bar chart ([charts/make_bar_chart.py](charts/make_bar_chart.py), rerun it too):

![Stack time after each milestone](charts/stack-time.svg)

An interactive column chart of the same cumulative times: [charts/cumulative-timing.html](charts/cumulative-timing.html).

On the RTX 2080 Ti, O1 to O10 together: **1.96 s against 6.38 s for the baseline, 3.26× faster.** With the CUDA variants
stacked (O9-C, O10-C, K1-C to K4-C): **1.61 s, 3.95× faster,** at 64.9 dB against the baseline and 28.57 dB against the
original photo (baseline 28.58 dB), with a peak of 3.1 GiB of GPU memory reserved (baseline 6.3 GiB). The steps that count
differ from the M4 Pro's:

- **Count on CUDA but not on the M4 Pro:** the layout fixes O5 and O7 (1.29× and 1.38× stacked) and the mask built once
  (O6, 1.04×).
- **Count on the M4 Pro but not on CUDA:** the gather and scatter fixes O2 and O3 (no change). K2-C and K3-C are correct and
  not slower, but they gain under 1.5% (0.997 and 0.993). They stay in the stack and in the default flags of
  [`src/fast/infer.py`](../../src/fast/infer.py), and the path chart shows them in red, as kept steps that do not help.
- K1-C (1.09×) and K4-C (1.05×) count on both, as do O1, O9 and O10.

![Path to the best time on the RTX 2080 Ti](charts/optimization-path-cuda.svg)

![Stack time after each milestone on the RTX 2080 Ti](charts/stack-time-cuda.svg)
