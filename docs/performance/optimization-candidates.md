# Optimization candidates

The optimizations to measure, relative to the baseline: the official ATD v1 code ([`src/official/atd_arch.py`](../../src/official/atd_arch.py),
commit `d25fd84`, changed only in its imports and one removed decorator). This is the plan the work started from; the results,
and the CUDA variants added later (O9-C, O10-C, K1-C to K4-C), are in [optimizations.md](optimizations.md), which is the index of
all flags.

Each optimization is a feature flag:

- **O1, O2, …:** standard PyTorch operations; no new kernel.
- **K1, K2, …:** a new kernel, written in Metal first (run through `torch.mps.compile_shader`), then CUDA.
- **B1, B2, …:** explored earlier and abandoned. Listed so they are not retried by accident; not part of the stack.

Every O and K flag must work on its own and stacked with the others. Each was measured two ways: alone on the baseline, and
added to the stack, in order. A third way, removed from the full stack, was planned but not done.

Every run is also a correctness check against the fp32 baseline output, with the category sort order forced to match
([why](../learning/atd-reading-notes.md#5-numerical-behaviour)): at least 90 dB in fp32, 55 dB with O1.

## O: standard PyTorch operations

| Flag | Name | Where in `atd_arch.py` | Effect on output |
|---|---|---|---|
| **O1** | fp16 with an fp32 island | model dtype; the last block's conv, its residual add and the final LayerNorm stay fp32; the shift mask is cast to fp16 | fp16 rounding |
| **O2** | Category gather with `index_select` | `AC_MSA.forward`: the first `feature_shuffle` | identical |
| **O3** | Category scatter with `index_copy_` | `AC_MSA.forward`: `index_reverse` and the second `feature_shuffle` | identical |
| **O4** | Drop the no-op padding copy | `AC_MSA.forward`: the `torch.cat` (`pad_n` is always 0) | identical |
| **O5** | Contiguous tokens after each block's convolution | `ATDB.forward`: `patch_embed` returns a transposed view, so every add in the next 6 layers inherits a bad layout | identical |
| **O6** | Shift mask built once, on the GPU | `ATD.forward`: `calculate_mask` builds 205 MB on the CPU every forward pass and copies it over | identical |
| **O7** | FFN without transposes | `ConvFFN` and `dwconv`: `fc1` writes channels-first, the depthwise conv reads it directly, `fc2` reads it as `addmm(b2[:, None], W2, h).t()` | rounding only |
| **O8** | Window attention: add position bias and mask in one pass | `WindowAttention.forward`: two broadcast adds over the full attention matrix | identical |
| **O9** | Window attention through fused SDPA, heads zero-padded 35 → 64 | `WindowAttention.forward`: the attention math | fp16 rounding |
| **O10** | Category attention through fused SDPA, heads zero-padded 35 → 64 | `AC_MSA.forward`: the attention math | fp16 rounding |

O9 and O10 use PyTorch's own fused attention kernel (`F.scaled_dot_product_attention`); padding the heads to a size it is compiled
for is what makes it run. On CUDA the kernel needs only a multiple of 8, so the CUDA variants O9-C and O10-C pad to 40 instead,
in the same zero buffer.

### Why they can run alone or stacked

Each flag replaces a separate set of lines, and none changes the shape or meaning of a tensor that another flag relies on:

- **O2, O3 and O4** touch three different lines of category attention's gather → attention → scatter path. **O10** replaces only the
  attention between them.
- **O5** changes the tokens' memory layout, not their shape. Every later step accepts either layout.
- **O6** only changes where the mask is built.
- **O7** stays inside the FFN and returns tokens of the same shape.
- **O1** changes only dtypes, and every other flag works in either dtype.

Two things to expect in the results:

- **O8 and O9 rewrite the same lines.** With both on, O9 takes precedence, so O8 gains nothing in the stack once O9 is on. Its
  ablation on the baseline still counts.
- **Some flags might help only together.** SDPA's fused kernel had only been probed in fp16, so O9 and O10 without O1 might
  have lost to the baseline's attention. Measured alone in fp32, they were 1.07× and 1.03× faster.

### Earlier fixes the official code does not need

These fixed mistakes made when the first-round rewrite (now the teaching copy [`atd.py`](../learning/code/atd.py)) was written, not problems in the official code:

| Earlier fix | Why the official code does not need it |
|---|---|
| Contiguous position bias | It already calls `.permute(2, 0, 1).contiguous()` |
| Block-end convolution batch stride | Its `PatchUnEmbed` view has a normal batch stride; the bug came from the first-round rewrite's 2-D `x.t().reshape(...)` |
| FFN second linear layer reading a transposed input | Only exists after the first FFN change; part of O7 |

## K: new kernels

K1 to K4 and the K1 versions K1.M and K1.R (model flags), and K1.Q (kernel variants timed alone, not model flags), are written
and measured ([optimizations.md](optimizations.md#k1-fused-window-attention), K1 details in [k1-window-attention.md](k1-window-attention.md)); K5 is not. When on, a K flag takes precedence over the O flags it replaces, and its ablations compare it with both the
baseline and those O flags.

| Flag | Name | Replaces, when on |
|---|---|---|
| **K1** | Fused window attention: shift, partition, position bias and mask computed inside the kernel; heads padded to 40 in registers (as planned; K1 and K2 as written do not pad) | O6, O8, O9, and the rolls and partition copies around them |
| **K1.M1 … K1.M7** | K1 with its matrix multiplies on Metal's 8 × 8 matrix instructions (`simdgroup_matrix`), heads padded to 40; versions in [k1-window-attention.md](k1-window-attention.md#3-k1m-the-versions) | K1 |
| **K2** | Fused category attention: the K1 kernel, with the gather and scatter done by its loads and stores | O2, O3, O4, O10 |
| **K3** | Fused dictionary attention (TDCA): normalise, score, scale, softmax, argmax and weighted sum in one pass (as written, the weighted sum stays a PyTorch matrix multiply: see optimizations.md) | dictionary attention's ordinary operations |
| **K4** | FFN epilogues: GELU after `fc1`; depthwise conv, GELU and residual add in one pass (as written, the first GELU is applied while staging the convolution's input, so `fc1` stays a plain matrix multiply: see optimizations.md) | parts of O7's FFN |
| **K5** | Counting sort for the 128 categories | `torch.sort`; only worthwhile inside K2 |

### Design notes for K1 and K2

**One attention core, two address functions.** Both attentions do the same thing to 256 pixels with 6 heads; only these differ:

| | Category attention (K2) | Window attention (K1) |
|---|---|---|
| Which pixels | `idx[group * 256 + i]`, from the sort | computed from window, position in it, and shift |
| Scale | learned, one per layer (0.09–6.7) | 1/√35 |
| Position bias | none | 31×31 table per head |
| Mask | none | −100 between regions, only in windows on the bottom row and right column |

For K1 this also removes the roll, partition and reverse copies, and the mask can be computed from coordinates instead of read.
The sort, argmax and linear layers stay in PyTorch. The library kernels to start from, and how they work, are in
[gpu-attention-kernel-atd-tutorial.md](../learning/gpu-attention-kernel-atd-tutorial.md#7-an-atd-kernel).

**Constraints on the Apple GPU** ([spec](../hardware/apple-m4-pro-macbook-pro-spec.md#kernel-limits)):

- **Threadgroup memory is 32 KiB.** For one head of one group in fp16, K and V padded to 40 channels take 20 KiB each, so they do
  not fit together: keep K there and stream V, or process the scores in blocks of rows.
- **8×8 matrix tiles.** 256 divides evenly; 35 does not. Pad to 40 in registers: exact, and 14% more arithmetic instead of 83%
  for O9's padding to 64.
- **fp16 is safe for Q, K and V.** The largest raw score seen was about 425 and the largest learned scale 6.7, far below fp16's
  limit. Accumulate the softmax sum in fp32.
- **No rebuild needed.** `torch.mps.compile_shader` runs Metal code on PyTorch tensors (checked with a small fp16 8×8 matrix shader),
  and `mx.fast.metal_kernel` does the same in MLX.

**Build in steps, with a gate at each** (fp16, the benchmark tile, forced sort order):

1. **Attention core only,** on already-gathered groups of 256, no bias or mask. Continue only if it beats SDPA on the same groups
   (O10's attention call).
2. **Add position bias and mask.** This is where window attention gains most: compare with O9's attention call including its bias.
3. **Add the two address functions,** removing the remaining copies.
4. **Measure the whole model** against the full O stack. Below about 1.2× faster, the kernel is probably not worth maintaining.

Each step must reach at least 55 dB against the fp32 baseline.

**Risks:**

| Risk | Mitigation |
|---|---|
| A straightforward kernel may be slower than the library's, which is well tuned | Gate 1: test the core alone first, and stop if it misses |
| Rounding changes look like bugs in the final image | Forced sort order in every test |
| Metal and CUDA need separate kernels | Share the design and tests, not the code |
| On the RTX 2080 Ti, PyTorch's attention already reaches 18 TFLOPS; earlier estimates put a custom kernel's gain there at only 1.15–1.3× | Build for Apple first; reassess CUDA with the new baseline. Done: on the RTX 2080 Ti, K1-C gave 1.09× and K4-C 1.05× stacked |

## B: explored and abandoned

From the first round of work, before the redo (its log and measurements have been retired, so the numbers below are from that
round and are not comparable with the redo's).

| Flag | Name | Why abandoned |
|---|---|---|
| **B1** | Pad heads with `F.pad` | `F.pad` runs at about 25 GB/s on the Apple GPU; it cost more than the attention it sped up |
| **B2** | Run attention in MLX inside the PyTorch model | once the PyTorch path was fixed, it lost to PyTorch's own fused attention |
| **B3** | `torch.compile` on every layer | 5.42 → 8.59 s, slower |
| **B4** | Fused SDPA at head size 35, unpadded | 35 is not a compiled size; it falls back to a slow path |
| **B5** | Convolution weights stored channels-last | no gain |
| **B6** | `.contiguous()` on the full bias inside attention | copies 616 MB per call for almost no gain |
| **B7** | Handwritten LayerNorm (RTX 2080 Ti) | no faster than PyTorch's |
| **B8** | Pad heads to 64 through the weights (Apple) | makes the QKV linear layer slower than copying into a zero buffer |
