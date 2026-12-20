# ATD on the Attention Kernel

This builds on [GPU Kernel Programming Through Attention](gpu-attention-kernel-tutorial.md): read that first. How the kernel works is
covered there and not repeated here. This tutorial covers only what ATD hands the kernel, where ATD fits it badly, and what an ATD-specific
kernel would change.

The numbers in steps 6 and 7 are for a 448 × 448 tile (200,704 pixels) in fp16 on the M4 Pro MacBook Pro, from the first round
of work, before the redo from the official code; that round's log is not kept. They explain the design. The kernel step 7 proposes
has since been built and measured as K1 (window attention), K2 (category attention) and K3 (dictionary attention): see
[optimizations.md](../performance/optimizations.md#k1-fused-window-attention). The code is `docs/learning/code/atd.py`.

**"Fused" in this tutorial** always means the library's generic fused attention kernel, PyTorch's `F.scaled_dot_product_attention`,
which is the kernel of the attention tutorial. Which attention uses it depends on the version of the code:

| Version | Window attention | Category attention | Dictionary attention |
|---|---|---|---|
| `docs/learning/code/atd.py` as shipped | not fused: separate matmul, softmax, matmul | not fused | not fused |
| **Best variant of the first round** ("today" below) | **library's fused kernel**, heads padded to 64 | **library's fused kernel**, heads padded to 64 | not fused: ordinary matmuls |
| ATD kernel (step 7), since built as K1 and K2 | a custom kernel that also absorbs the surrounding steps | the same custom kernel | a separate, smaller one, since built as K3 |

Window and category attention are both plain self-attention, so the library kernel fits them. Dictionary attention does not fit it
(step 2).

## Overview

**What ATD gives the kernel:** steps 1–5 follow one layer's data. **What it costs today:** step 6. **What an ATD kernel would change:**
step 7.

### 1. One layer: two ways to group pixels, then the same self-attention

![Pixels are grouped by location into windows, or by category into groups of 256; both go through the same self-attention; dictionary attention supplies the categories](charts/atd-01-layer.png)

**The intuition:** each pixel looks at 256 others twice, chosen two ways.

- **By location (window attention):** the 256 pixels of its 16 × 16 window.
- **By content (category attention):** 256 pixels of the same category. **Dictionary attention** decides the categories: it compares
  every pixel with 128 learned tokens, and the best match is the pixel's category. Sorting by category and cutting the list into groups
  of 256 makes "windows" of similar content. A small category's group can gather pixels from across the image; a large category's groups
  are strips of rows (step 4).

Both groupings feed the **same self-attention call**, 784 sequences × 6 heads × 256 tokens; only the grouping differs. Dictionary
attention also adds its own output, so a layer's result is input + window + category + dictionary.

**The big picture:** layer by layer, each pixel's representation is refined from three sources: **local** information from its window
neighbours (the shifted windows let it cross window borders over the layers), **non-local** information from pixels of the same
category, which for small categories can be far away (category attention), and a **global summary** of the image (dictionary attention: the 128 tokens are
updated from all pixels). The categories are learned similarity, not object classes, though they tend to follow content such as texture
and colour. Fixed groups of 256 keep the cost in check: 784 × 256² ≈ 51 million scores per head per tile, against 200,704² ≈ 40 billion
for every pixel attending to every other, about 784× fewer, and growing only linearly with image size.

Beware the names: **category attention does not compute the categories, it uses them**; dictionary attention computes them.

| Attention | Kind | Each pixel attends to | Score before softmax | Produces | Can use the library's fused kernel? |
|---|---|---|---|---|---|
| **Dictionary** (TDCA) | cross-attention | the 128 dictionary tokens | **cosine** (q and k normalised) × a learned factor per token | its output, **plus each pixel's category** | No (step 2) |
| **Window** (SW-MSA) | self-attention | the 256 pixels of its 16 × 16 window | q · k × 1/√35 + position bias (+ shift mask) | its output | Yes (step 3) |
| **Category** (AC-MSA) | self-attention | the 256 pixels of its group, after sorting by category | q · k × one learned number (0.09 to 6.7) | its output | Yes (step 4) |

Only dictionary attention normalises q and k; each of the three scales its scores differently.

Q, K and V for window and category attention come from one `wqkv` matrix multiplication (Q, K and V side by side; FAQ 2 of the attention tutorial), and each ends with its own `proj`.

### 2. Dictionary attention gives each pixel a category

Each block keeps a **dictionary** of 128 tokens, each 210 channels like a pixel. They start as learned values, and after every layer but
the last they move toward a weighted average of the image's own pixels (the ADR step), so they come to describe this image's content.

**Dictionary attention is regular attention: queries, keys, values, softmax, weighted sum of values. Everything is the same except:**

1. **It is cross-attention, not self-attention.** The queries are pixels, but the keys and values are the 128 dictionary tokens, one per
   category. Every pixel in the image attends to the same 128 tokens, never to other pixels. (Window and category attention are
   self-attention: queries, keys and values all come from pixels.)
2. **The score is a cosine.** Q and K are normalised to length 1 first (`F.normalize`), so their dot product is the cosine of the angle
   between them, cos(a, b) = a·b / (‖a‖ ‖b‖): only directions count, not lengths.
3. **The scale is learned per token** (between 1 and about 5.9) instead of the fixed 1/√35.

| | Regular self-attention (window and category) | Dictionary attention (cross-attention) |
|---|---|---|
| Queries | pixels × W_Q | pixels × `wq` (210 → 20) |
| Keys and values | the 256 pixels of the group, × W_K and × W_V | **the 128 tokens**, × `wk` (210 → 20) and × `wv` (210 → 210) |
| Score | q · k × 1/√35 | **(q / ‖q‖) · (k / ‖k‖) × per-token scale** |
| Then | softmax, weighted sum of values | the same |

**The category** is the token with the largest score, a number from 0 to 127 (the argmax). It is all that category attention needs from
this step. The pixels are then sorted by category (step 4).

Dictionary attention cannot use the library's fused kernel: its keys are 128 tokens, not 256 pixels, and the per-token factor is not a plain scale.
It runs as ordinary matrix multiplications.

### 3. Window attention: sequences from windows

![Regular windows in even layers; the grid moved by 8 pixels in odd layers; the wrapped corner window has 4 pieces](charts/atd-02-windows.png)

The image is cut into 16 × 16 windows, 784 per tile, and each window's 256 pixels are one sequence. Every other layer (18 of the 36) moves
the grid by 8 pixels so pixels on either side of a border can meet: ATD rolls the image with `torch.roll`, cuts the usual grid, and rolls
back afterwards. The 55 windows along the right and bottom edge then hold pieces from opposite sides of the image.

ATD passes two things through the kernel's optional mask (step 4 of the attention tutorial):

| Layer | Passed as the mask | Size |
|---|---|---:|
| Unshifted | the learned relative-position bias, looked up from a 961 × 6 table; the same for every window (batch stride 0) | 0.8 MB |
| Shifted | that bias plus −100 between pixels of different pieces, which makes their weight effectively zero | 616 MB |

### 4. Category attention: sequences from sorted pixels

![Pixels sorted by category, cut into groups of 256 regardless of category boundaries](charts/atd-03-category.png)

ATD sorts the pixels by category (stably), cuts the sorted list into 784 groups of 256, and each group is one sequence; a group can span
two or more categories (FAQ 1). Each group then runs plain self-attention (the library's fused kernel in the best variant): Q, K, V from `wqkv` and a plain dot product, **no cosine** (that is only in dictionary attention), with no mask and a learned scale,
`exp(min(logit_scale, ln 100))`, instead of 35^-0.5; in this checkpoint it ranges from 0.09 to 6.7 across layers (the 100 is only a clamp).

**Groups are not random samples of a category.** The sort is stable, so within a category the pixels stay in raster order. A large
category's groups are therefore horizontal strips: 256 consecutive pixels of a 448-wide tile are part of one row. Only small categories
gather pixels from across the image. (The paper calls the order within a category a "random shuffle"; with a stable sort it is not.)

**Category use is very uneven** (measured on 2 images, [atd-reading-notes.md §3](atd-reading-notes.md#3-how-v1-works-in-the-code)):
layers used anywhere from 1 to 114 of the 128 categories, and some layers put every pixel in one category. In those layers category
attention is attention over row strips.

The sort is temporary: each pixel's result is written back to its place in image order,
goes through `proj`, and is added to the layer's input with the other two attentions' outputs.

### 5. Both: 35 channels per head

![35 is not a multiple of 8; 40 would be 88% useful but is not compiled; 64 is 55% useful](charts/atd-04-head-size.png)

Each pixel's 210 channels are split into 6 heads of 35. 35 has no kernel (step 5 of the attention tutorial), so the heads are padded to 64
with zeros and the result sliced back to 35.

### 6. What it costs today

![roll, cut into windows, pad, fused attention, slice, un-window, roll back; bias built separately](charts/atd-05-steps.png)

"Today" is the best variant of the first round (see the table at the top): contiguous bias, and the library's fused kernel with heads padded to
64. The kernel call is one of eight steps, and each of the others is a full pass over memory.

| Over a tile, all 36 layers | ms |
|---|---:|
| `wqkv` (210 → 630) | 435 |
| Window attention: padding and the library's fused kernel | 812 |
| Window attention: rolls, cutting into windows and back | 277 |
| Window attention: building bias + mask | 105 |
| Category attention: padding and the library's fused kernel | 786 |
| Category attention: sort 39, gather 88, scatter 36 | 163 |
| Both `proj` (210 → 210) | 393 |

Two pitfalls, both found by measuring:

- **The mask's layout.** The kernel reads each lane's 2 mask values as adjacent in memory; if the mask's last stride is not 1, PyTorch
  first copies the whole 616 MB mask on every call. ATD's bias, built with `.permute(2, 0, 1)`, had stride 6: 33.7 ms per layer instead of
  13.7 ms. Once contiguous, the mask costs about 1 ms per call.
- **How to pad.** For one layer's qkv: `F.pad` 29.5 ms; copying into a zero-filled buffer made once and reused 4.0 ms; padding through the
  weights (`wqkv` 210 → 1152) 19.5 ms against 12.0 for the plain matmul. With the zero buffer, padding plus the library's fused kernel beat the
  hand-written attention at 35 channels by 3× per layer (41.9 → 13.7 ms).

### 7. An ATD kernel

An ATD kernel would fold the other steps into the kernel's own loads, mask and store (all described in the attention tutorial):

| Part of the kernel | What an ATD kernel would change |
|---|---|
| Head size | Compile for 40 (5 tiles, 37% less arithmetic than 64); pad 35 → 40 in shared memory |
| Q, K, V loads | Read rows straight from the qkv image, with the shift and window as address arithmetic; for category attention, through the sort index |
| Mask | Compute the bias from the 961 × 6 table (small enough for shared memory) and the shift mask from the window's position |
| Store | Write each result to its pixel's place in the image, or back to its unsorted position |

Estimated in the first round: about 0.8 s saved on window attention and 0.5 s on category attention, on a 4.85 s tile. These were
estimates from floors. Measured since, on top of O1–O10: K1 saved 0.66 s (5.34 → 4.68 s) and K2 0.25 s (4.68 → 4.42 s), and K1
needs no padding at all. A modified kernel can be compiled from Python at
run time with `torch.mps.compile_shader(source)` or `mx.fast.metal_kernel(...)`; both were checked to work on the M4 Pro.

---

## FAQ

### 1. Why can a group span two or more categories?

Because the groups have a fixed size, 256, chosen for computation:

- **Categories vary wildly in size.** Measured layers used from 1 to 114 of the 128 categories (step 4), so some categories hold most of
  the image and many hold none. Grouping exactly by category would give sequences of very different lengths, which cannot go into one
  batched kernel call without heavy padding.
- **It caps the cost.** Attention grows with the square of the sequence length. In a layer that puts all 200,704 pixels in one category,
  that category attending to itself would be 40 billion scores per head. Groups of 256 keep every sequence at 256 × 256.
- **It makes one uniform batch:** 200,704 pixels / 256 = 784 equal sequences, a single kernel call, the same shape as window attention.

The price: a large category is split over several groups, which are row strips, so a pixel sees only 255 others of its category, mostly
its row neighbours; and groups at category boundaries mix categories whose token numbers are adjacent but whose content need not be similar.

This is not an error against the model: ATD was trained with exactly this grouping, so its weights expect it. It approximates only the
idealised "attend to your whole category".

### 2. How much do the trained categories matter, and where?

Less than the story suggests, going by the paper's own ablations ([atd-reading-notes.md §2](atd-reading-notes.md#what-they-found)). These were
run on a smaller, rescaled ATD-light, one training run each, PSNR in dB:

| Model | Urban100 | Manga109 |
|---|---:|---:|
| Window attention, dictionary attention and ADR, no category attention | 26.36 | 30.79 |
| + category attention (the full model) | 26.51 | 30.98 |

| Grouping for category attention | Urban100 |
|---|---:|
| None (window attention only) | 26.25 |
| Categories from a **random, untrained** dictionary | 26.46 |
| Categories from the trained, adaptive dictionary | 26.51–26.54 |

- **Category attention matters:** it is the largest single gain in the model, about 0.15–0.2 dB.
- **The trained categories matter much less:** random grouping already gets most of that gain; training the dictionary adds only
  0.05–0.08 dB. So much of the benefit seems to come from each pixel seeing 256 pixels beyond its window, not from those pixels being
  similar. The pictures of categories following sky and foliage are selected examples, not measurements.
- **Where:** on images with repeated structure. The gains over the previous best model are largest on Urban100 (buildings, about
  0.2 dB) and Manga109 (line art), and 0.01–0.09 dB on the other benchmarks, within what training noise can produce.

For kernel work this cuts both ways. The categories cannot be skipped or approximated, because the model was trained with them and a
different grouping is a different model. But exact agreement with the reference output is the wrong test: a tiny rounding change flips a
category near a boundary and changes the output without making it worse (§5 of atd-reading-notes.md), so a kernel must be tested with the
reference's categories forced.

---

The charts are explanatory sketches drawn by [`charts/make_attention_charts.py`](charts/make_attention_charts.py).
