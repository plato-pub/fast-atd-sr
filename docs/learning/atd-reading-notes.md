# ATD algorithm research

What Adaptive Token Dictionary (ATD) is, what its papers claim and how far to trust them, which version our checkpoint is,
and how the model behaves numerically.

Where a tutorial already explains something, this links to it instead of repeating it:

- [Transformer SR tutorial](transformer-sr-tutorial.md): the backbone ATD builds on, windows, the position bias, PixelShuffle.
- [ATD on the Attention Kernel](gpu-attention-kernel-atd-tutorial.md): how ATD's three attentions compute, and what they cost.
- [Data flow in pictures](atd-visual-dataflow.md): the same steps on real data.

Claims are labelled where it matters: **[code]** read from source, **[paper]** stated by the authors, **[measured]** run for this
document ([setup](#9-how-the-measurements-were-made)), **[inferred]** reasoning not yet tested.

## 1. Key findings

1. **Our checkpoint is ATD v1 (CVPR 2024), not the official code's current version.** The official repository's `main` is now v2
   (TPAMI 2026), a different architecture. `4xNomosWebPhoto_atd` loads strictly into v1 at commit `d25fd84`, the reference.
2. **Comparing output pixels end to end does not work as a test.** Input noise of 1e-6 already moves the output to 40–45 dB PSNR
   against itself, because rounding flips some pixels' categories. With the categories held fixed, agreement is 99–110 dB. Test
   with a **forced permutation** ([§5](#5-numerical-behaviour)).
3. **Plain fp16 fails,** first because the fp32 shift mask makes one matrix multiply mix fp32 and fp16, then, with the mask cast,
   because of one overflow in the last block's convolution. Casting the mask and keeping three operations in fp32 fixes it
   ([precision](#precision)).
4. **Tiling changes the result by design,** because two steps look at the whole image ([§6](#6-tiled-inference)).
5. **By the paper's own numbers, most of ATD's gain comes from grouping pixels across the image at all, less from what the
   dictionary learns** ([§2](#what-they-found)).

## 2. The papers

### The problem

Transformer SR models improve each pixel by attending to other pixels. Full attention costs grow with the square of the pixel
count, so SwinIR and HAT restrict it to small windows ([Transformer SR tutorial, §5](transformer-sr-tutorial.md#5-the-cost-problem-and-windows)).
The price is a limited view: a pixel cannot borrow from a matching texture on the other side of the image. ATD v1 (*Transcending
the Limit of Local Window*, [arXiv 2401.08209](https://arxiv.org/abs/2401.08209)) is an attempt to see the whole image cheaply.

### The idea: a dictionary, read by attention

The authors start from pre-deep-learning SR by sparse coding. There, a blurry patch is written as a mix of a few "atoms" from a
learned dictionary of blurry patches, and the same mix of matching sharp atoms rebuilds the sharp patch. Attention has the same
shape: similarity weights pick items, and a weighted sum rebuilds the output. So the paper makes the dictionary a set of 128
learned tokens and adds three pieces to each layer:

- **Token dictionary cross-attention (TDCA).** Every pixel attends to the 128 tokens. Since 128 is far fewer than the number of
  pixels, the cost grows only linearly with image size, with no windows.
- **Adaptive dictionary refinement (ADR).** After each layer, each token is redrawn as an average of the pixels that matched it,
  moving part-way from its old self. A generic "sky" token becomes this photo's sky. In k-means terms, it is one soft update of
  the centroids, with the attention weights as the assignments. Because each token now summarises the whole image, a pixel that
  reads it in the next layer sees far beyond its window.
- **Category attention (AC-MSA).** Each pixel's best-matching token is its category. Pixels are sorted by category and cut into
  equal groups, and ordinary self-attention runs inside each group: similar pixels attend to each other wherever they are.

Each layer runs window attention, TDCA and category attention side by side and adds their outputs: local neighbours, a summary of
the image, and similar distant pixels. How each computes is in [ATD on the Attention Kernel](gpu-attention-kernel-atd-tutorial.md#1-one-layer-two-ways-to-group-pixels-then-the-same-self-attention).

### What they found

**ATD edges past HAT at the same size.** The clearest margin is Urban100, about 0.2 dB at every scale (×4: 28.17 vs 27.97). On
Set5, Set14 and BSD100 the gaps are 0.01–0.09 dB, and ATD is behind on Set5 ×2. Compute is about the same: 417G vs 412G FLOPs,
20.3M vs 20.8M parameters. The 0.75M-parameter ATD-light also beats its peers. **[paper]**

**Category attention brings most of the gain.** The component ablation, PSNR in dB on a small model **[paper, Table 1]**:

| Components | Urban100 | Manga109 |
|---|---:|---:|
| Window attention only | 26.25 | 30.66 |
| + TDCA | 26.32 | 30.76 |
| + ADR | 26.36 | 30.79 |
| + category attention | 26.51 | 30.98 |

**But the categories need not be good.** Grouping with a random, untrained dictionary already lifts Urban100 from 26.25 to
26.46 dB; the trained, refined dictionary adds only 0.05–0.08 dB on top **[paper, Table 2]**. Bigger groups keep helping (26.36,
26.44, 26.51, 26.55 dB for groups of 0, 64, 128, 192), while a bigger dictionary stops helping at 64 tokens **[paper, Table 3]**.

So the safe reading is: letting pixels attend across the whole image matters; which pixels end up grouped together matters
much less. The [ATD tutorial's FAQ](gpu-attention-kernel-atd-tutorial.md#2-how-much-do-the-trained-categories-matter-and-where)
discusses what this means for our checkpoint.

### What to be careful about

- **Small margins from single runs.** No seeds or error bars. Outside Urban100 and Manga109 the gains over HAT are within
  ordinary training noise, and the ablation steps of 0.03–0.05 dB are just as thin.
- **The training recipe changed too.** ATD's second stage trains on larger patches (96×96); the paper does not separate that
  from the architecture's effect.
- **Several claims are argued, not measured.** The paper says a category's split into groups is a "random shuffle", so groups
  still sample the whole image; with the stable sort in the code it is reading order, and groups of a large category become
  horizontal bands ([visual data flow §7](atd-visual-dataflow.md#7-categories-sorting-and-groups)). It says groups mixing two categories have
  "almost no impact"; untested.
- **No speed or memory figures,** only FLOPs. The sort and gather that category attention needs are never timed.
- **Narrow testing:** synthetic benchmarks and fidelity metrics only, no real-world degradations or perceptual metrics.
- **Small table errors:** Table 6 has HAT's Urban100 SSIM as 0.9368 (Table 4: 0.8368) and ATD's Manga109 PSNR as 32.63
  (Table 4: 32.62).

### Where it sits

ATD keeps the SwinIR/HAT backbone and changes only the attention inside each layer. It borrows coupled sparse-coding dictionaries
(Yang et al.), image-specific dictionary learning (Mairal et al.) and equal-size bucketing from non-local sparse attention (NLSA).

### ATD v2

The v2 paper ([arXiv 2603.02581](https://arxiv.org/abs/2603.02581)) is a different model, and our checkpoint cannot use it.
Evidence that the checkpoint is v1 **[measured]**: it has `sigma`, `norm3`, `attn_aca.logit_scale` and a 128-entry
`attn_atd.scale`, no `fc_td`, and all 1,025 tensors load into v1 with `strict=True`.

| | v1 (CVPR 2024) | v2 (TPAMI 2026) |
|---|---|---|
| Official code | commit `d25fd84` | `main`, read at `c064084` |
| Channels / heads (head size) | 210 / 6 (35) | 216 / 4 (54) |
| Dictionary tokens | 128 | 512 |
| Dictionary between layers | refined after each layer (ADR) | fixed within a block |
| Dictionary attention scale | one per token, clamped to [0, 1] | one scalar, clamped to [0, 3] |
| Category attention scale | learned, at most 100 | fixed 1/√head size |
| Feed-forward network | ConvFFN | also receives an embedding of the pixel's category |
| ×4 PSNR, Urban100 / Manga109 **[paper]** | 28.17 / 32.62 | 28.24 / 32.71 |

Both use 6 blocks of 6 layers, 16×16 windows and groups of 256. v2 reports 137 / 612 / 2,530 ms at 128² / 256² / 512² input on
an RTX 4090 **[paper]**: a different model on a different GPU, so not our baseline.

## 3. How v1 works, in the code

The backbone is the standard one from the [Transformer SR tutorial, §2](transformer-sr-tutorial.md#2-the-shape-of-an-sr-network):

```
LR image -> mirror-pad to multiples of 16 -> subtract mean -> conv 3x3 -> LayerNorm
  -> 6 blocks: [6 layers -> conv 3x3] + residual
  -> LayerNorm -> conv 3x3 + shallow-feature residual
  -> conv to 64 ch -> (conv + PixelShuffle x2) twice -> conv to RGB -> add mean -> crop
```

Because the tail's last channel count bakes in the scale, a ×4 checkpoint can only enlarge ×4; the paper trains one model per
scale, fine-tuning ×3 and ×4 from ×2. Each block owns a learned dictionary of 128 × 210. One layer, with N pixels:

```
h    = LayerNorm(x)
qkv  = Linear(h)                       # N x 630, shared by window and category attention
A, t = TDCA(h, dictionary)             # A: N x 128 similarity table, t: N x 210
x    = x + window_attn(qkv) + t + category_attn(qkv, argmax(A))
x    = x + ConvFFN(LayerNorm(x))
dictionary = ADR(dictionary, A, x)     # skipped in the last layer of a block
```

What the code does that a reimplementation must keep **[code]**:

- **Dictionary attention:** cosine similarity in 20 dimensions, times `1 + clamp(scale, 0, 1) · ln 128` per token, softmax over
  the 128 tokens. Because the factor is per token, it can change which token wins
  ([ATD tutorial, step 2](gpu-attention-kernel-atd-tutorial.md#2-dictionary-attention-gives-each-pixel-a-category)).
- **Category attention:** stable sort by category, groups of 256 that cross category boundaries, no mask, no position bias, and a
  learned scale `exp(min(logit_scale, ln 100))`, measured at 0.09–6.7 **[measured]**. The code pads the sorted list to a multiple
  of 256, but that never triggers here: the image is padded to multiples of 16 on both sides, so N is a multiple of 256.
  Sorting belongs to category attention only; ADR uses the soft weights in A, not the categories.
- **Category use is very uneven [measured, 2 images]:** layers used 1 to 114 of the 128 categories, and some put every pixel in
  one. Kernels cannot assume balanced categories ([visual data flow §7](atd-visual-dataflow.md#7-categories-sorting-and-groups) shows one photo).
- **Window attention:** standard Swin-style, 16×16 windows, scale 1/√35, a learned position bias, and an 8-pixel roll in every
  second layer. The shift mask uses **−100, not −∞** ([visual data flow §5](atd-visual-dataflow.md#5-the-shift-and-its-mask)).
- **ConvFFN:** `Linear 210→420 → GELU → y + GELU(DWConv5x5(y)) → Linear 420→210`.
- **ADR:** `dictionary = s · dictionary + (1 − s) · softmax(InstanceNorm(Aᵀ)) · x`, with `s = sigmoid(sigma)` per token, measured
  at 0.17–0.98 **[measured]**, so refinement is substantial and cannot be skipped.
- **Position:** only window attention has a position term. Dictionary tokens sit nowhere in the image, and category groups span
  arbitrary distances, so both are content-only; position comes back through window attention and the convolutions.

### Where the paper and the code differ

Follow the code.

| The paper says | The code does |
|---|---|
| Groups of 128 | **256** in the official ×4 config (and in neosr and spandrel) |
| σ weights the new dictionary | `sigmoid(sigma)` weights the **old** one |
| Splitting a category is a random shuffle | Stable sort: reading order, so horizontal bands |
| (Not stated) which ×4 tail | 64 channels, then two ×2 conv + PixelShuffle stages, as in SwinIR ×4 |
| (Not stated) whether metrics use luminance | The official test config sets `test_y_channel: yes` |

Matching shapes do not prove matching computation, so I compared v1's functions with neosr (probably the checkpoint author's
training framework) and spandrel (a common loader) **[code]**. The computation is the same in all three, except that neosr uses a
different input mean (§4).

## 4. The checkpoint

[`4xNomosWebPhoto_atd`](https://huggingface.co/Phips/4xNomosWebPhoto_atd) by Philip Hofmann, released 2024-06-07: the official ×4
model fine-tuned for 460,000 iterations on photos with realistic noise, lens blur and JPEG/WebP recompression. 20,260,929
parameters in fp32, SHA-256 `ca0e7a3ecbb042dad1695d4dd3b73cf355af6db822984b61ac363e42fac7dff1`. The model card says
"CC-BY-0.4"; the Hugging Face metadata says CC-BY-4.0.

Two settings change the output but **are not stored in the file**:

| Setting | Use | Why | The alternative gives **[measured]** |
|---|---|---|---|
| Group size | **256** | Official ×4 config, neosr and spandrel all use it (the paper's text says 128) | 128: 37–40 dB vs reference |
| Input mean | **(0.4488, 0.4371, 0.4040)**, configurable | Official code and spandrel use it. neosr switched to 0.5 on 2024-04-07, before this release, so the author may have trained with 0.5; the card does not say. On two images the official mean scored 0.02 and 0.15 dB higher. | 0.5: 35–39 dB vs reference |

## 5. Numerical behaviour

Output against the fp32 reference, on 2 to 4 Kodak images downscaled 4× **[measured]**:

| Change | Categories free to change | Categories forced to the reference's |
|---|---|---|
| Same device, run twice | identical | identical |
| Input noise of 1e-6 | 40–45 dB | 99–110 dB |
| MPS instead of CPU, both fp32 | 39–46 dB | 128–131 dB |
| fp16 with the fp32 island (below) | 39–44 dB | 60–69 dB |
| bf16 | 37–43 dB | |
| Sort ties in reverse order | 38–41 dB | |
| Sort ties in random order | 34–38 dB | |

**Why:** a tiny rounding difference flips the winning token of a pixel near a tie. That moves it in the sorted list, which shifts
later pixels into different groups, and the difference compounds through 36 layers. The result is a different valid image, not a
worse one: PSNR against ground truth barely moves. Even the order of pixels within a category matters (the tie rows), so
reproducing the reference needs the stable sort, though nothing shows it gives better images.

**Tests to use:**

1. **Kernel:** compare with the reference operation on captured inputs, with the same sort order.
2. **Model, forced permutation:** replay the reference's 36 sort orders. Targets: at least 90 dB in fp32, 55 dB in fp16.
3. **Model, free-running:** on real photos, quality against ground truth must match the reference within its own spread under
   1e-6 input noise.

### Precision

Run as it is, the official code does not run in fp16 at all: its fp32 shift mask makes one matrix multiply mix fp32 and fp16
("Expected arguments of same type"). With the mask cast, pure fp16 and fp16 autocast both give entirely non-finite images. The first overflow is in `layers.5.conv`, whose fp32 output
reaches about 1.6e6, beyond fp16's 65,504; the overflow count is exactly one channel's worth of pixels. Keeping that convolution,
its residual add and the final LayerNorm in fp32 fixed all four images, with PSNR against ground truth 0.004–0.022 dB higher than
fp32 in this early test. With the sort running freely, such differences are within the ±0.02 dB that category flips cause: the
redo measured O1 at 28.56 dB against 28.58 dB on the parrot ([O1](../performance/optimizations.md#o1-half-precision-fp16-with-an-fp32-island)). This fits spandrel marking ATD as not supporting fp16. The shift mask must also be cast to fp16, or it promotes attention
back to fp32. Test more images, especially scans, before relying on this.

## 6. Tiled inference

Two steps see the whole input: category grouping, and ADR's normalisation and softmax over all pixels. So no overlap makes tiled
output equal whole-image output. With 64×64 tiles on two images **[measured]**:

| Overlap per side | PSNR vs whole image |
|---:|---|
| 0 | 31–34 dB |
| 16 | 33–37 dB |
| 32 | 34–38 dB |

Whole-image output is not automatically better. The checkpoint was fine-tuned on 128 and 192 px crops, 1,000–2,300 tokens, and
large inputs put the grouping and ADR far outside that range **[inferred]**. PSNR against ground truth was not worse with tiles
(0.00 to +0.10 dB); the real risk is visible seams. Use the largest tile that fits, blend the overlaps or keep only each tile's centre (as `src/fast/infer.py` does), inspect seams by eye, and
keep tile size and position identical when comparing implementations.

## 7. Where the arithmetic is

Multiply-adds per pixel per layer **[code]** (norms, softmax, sort and memory movement not counted):

| Component | MACs | Share |
|---|---:|---:|
| Feed-forward linear layers | 176,400 | 25.8% |
| Shared QKV projection | 132,300 | 19.4% |
| Window attention + projection | 151,620 | 22.2% |
| Category attention + projection | 151,620 | 22.2% |
| Dictionary attention | 33,640 | 4.9% |
| ADR | 26,880 | 3.9% |
| Depthwise convolution | 10,500 | 1.5% |
| **Total** | **682,960** | |

About 1.6 TMAC for a 256×256 input, 6.4 for 512×512. Window and category attention do the same arithmetic, yet an early profile on
the M4 Mac mini found category attention 2.6× slower; the cause turned out to be a gather, not the sort. Measured times, and what has been tried, are in
[optimizations.md](../performance/optimizations.md) and the [ATD tutorial, step 6](gpu-attention-kernel-atd-tutorial.md#6-what-it-costs-today).

## 8. Notes for CUDA (RTX 2080 Ti, Turing)

These notes predate the CUDA work; its results are in [optimizations.md](../performance/optimizations.md#cuda-variants).

- **No FlashAttention.** In PyTorch 2.7, the Flash and cuDNN attention backends need SM 8.0 or newer (confirmed with 2.14.1:
  "No available kernel"); the memory-efficient backend
  accepts SM 5.0 and newer, in fp16 or fp32 **[code]**.
- **Head size 35 blocks that backend in fp16.** On Turing it needs a head size divisible by 8, or PyTorch falls back to the path
  that builds full attention maps **[code]**. Zero-pad Q, K and V (to 40 here, as [O9-C](../performance/optimizations.md#o9-c-window-attention-heads-padded-to-40) does;
  64 on Apple, as [O9](../performance/optimizations.md#o9-window-attention-through-scaled_dot_product_attention) does), pass
  the scale explicitly, and slice back to 35. Identical results **[measured, CPU]**.
- **Use fp16 with the fp32 island,** not bf16: Turing has no native bf16.
- **In a custom kernel, sort by counting:** there are only 128 categories. Unordered atomic bucketing may be faster, but its output
  would change between runs.

Open questions:

- Which input mean was the checkpoint trained with? The author could confirm.
- Does CUDA's `torch.sort(stable=False)` keep reading order? It did on MPS; force `stable=True` anyway.
- Does the chosen PyTorch build support Turing? Yes: 2.14.1+cu126 lists `sm_75` ([server spec](../hardware/gpu-server-spec.md#this-project)).
- Does the fp16 recipe hold on scans and larger inputs?

## 9. How the measurements were made

- Apple M4 Mac mini, 16 GB, PyTorch 2.15.0, CPU and MPS. v1 code from `d25fd84` with only its imports changed.
- Kodak images 01, 08, 19 and 23, bicubically downscaled 4× to 192×128 or 128×192. The mean, group-size, tie-order, tiling and
  category-use tests used only 08 and 19. Reference: fp32, official mean, group size 256.
- Ground-truth PSNR is RGB over the full image. It is low (20–29 dB) because this model restores degraded photos rather than
  inverting bicubic downscaling, so use it only to compare.
- A small sample, meant to find risks rather than benchmark. The scripts were throwaway and are not in the repo.

## 10. Sources

- ATD v1 paper: <https://arxiv.org/abs/2401.08209>; v2 paper: <https://arxiv.org/abs/2603.02581>
- Official code: <https://github.com/LabShuHangGU/Adaptive-Token-Dictionary>
  ([v1 architecture file](https://github.com/LabShuHangGU/Adaptive-Token-Dictionary/blob/d25fd84/basicsr/archs/atd_arch.py))
- Checkpoint: <https://huggingface.co/Phips/4xNomosWebPhoto_atd>,
  [GitHub release](https://github.com/Phhofm/models/releases/tag/4xNomosWebPhoto_atd); sibling model card naming neosr:
  <https://huggingface.co/Phips/4xRealWebPhoto_v3_atd>
- neosr, read at `e61763b`; mean change in
  [`417432c`](https://github.com/neosr-project/neosr/commit/417432c91d78f7c45b2a25a1a518ceb13b86777a)
- spandrel ATD loader, read at `e1f2ea1`: <https://github.com/chaiNNer-org/spandrel>
- PyTorch 2.7 attention backend checks:
  [`sdp_utils.cpp`](https://github.com/pytorch/pytorch/blob/v2.7.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
