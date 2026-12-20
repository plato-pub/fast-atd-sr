# Project history

The requirements, how they were refined, the questions and challenges raised, and the decisions taken, in chronological order.
Enough to redo most of the work; current numbers are in [performance/optimizations.md](performance/optimizations.md).
**Q** marks a question or challenge from the project owner; **D** marks a decision.

## Fixed facts

| | |
|---|---|
| Goal | faster ×4 super-resolution inference with ATD, with no retraining and no loss of quality |
| Model and checkpoint | ATD v1, `4xNomosWebPhoto_atd`; reference code is the official repository at commit `d25fd84` (the current `main` is a redesign that does not load this checkpoint) |
| Configuration | embed dim 210, 6 blocks × 6 layers, 6 heads × 35 channels, window 16, category size 256, 128 dictionary tokens, reduced dim 20 |
| Benchmark | a 448 × 448 tile of `samples/knitter_input.png` (rows 200–647, columns 150–597), on an M4 Pro MacBook Pro on its 96 W charger (Metal) and an RTX 2080 Ti (CUDA) |
| Quality check | the Kodak parrot (`samples/k23_clean_input.png`) against its original photo |

## 1. Initial requirements

- **Research ATD and find where the time goes.** Findings that shaped everything after:
  - Final images cannot be compared directly: tiny rounding differences change the category sort and move the output to
    40–45 dB. **D:** correctness is always checked with the reference's sort order replayed (99–142 dB when correct).
  - Plain fp16 overflows in one convolution of the last block. **D:** fp16 keeps an fp32 island there.
- **Q: Is the checkpoint good enough to optimise?** Yes, from before/after comparisons with the original code.
- **Observe the GPU load.** The GPU was ~97% busy but at about 10% of its matrix-multiply speed: time went to moving data
  (the category gather, layout copies), not arithmetic.
- **Assess a fused kernel, without writing it yet.** A fused kernel pays only if it covers more than category attention;
  plain PyTorch fixes come first.
- **Assess on the CUDA server too.** In the first round (since retired, against a different baseline and image), PyTorch fixes
  alone gave 4.1× on the RTX 2080 Ti, and a custom attention kernel was estimated to add at most 1.42×. The redo measured 3.26×
  for O1–O10 and 3.95× with the CUDA variants (section 10).

## 2. Refining the target

- **D: Apple (MLX/Metal) first, then CUDA,** for kernels.
- **Q: Should the full painting be THE benchmark?** **D:** the painting is the realistic case, but iteration uses the fixed
  448 × 448 tile, timed on an idle machine (the shared Mac mini gave unreliable times). Five runs on the MacBook agreed within
  0.1%.
- **Q: Would JAX/XLA be faster?** No: its Apple GPU support is abandoned, and MLX offers what XLA would.
- **Q: What would an MLX port take, how much would be duplicated, and is a refactor into swappable functions readable?**
  **D:** swap at coarse functions, not per operation.
- **Q: Does the code use PyTorch's fused attention?** No, attention was written out by hand.
- **Q: How much would MLX attention gain?** At most 1.15×; even removing attention entirely would give only 1.62×.
  - **Q: "This does not jive with optimizations.md?"** The two numbers measured different things; resolving it exposed a
    layout bug and a 1.32× PyTorch-only win.
- **Q: What is the time breakdown (convolution, attention, fully connected, dictionary attention)?**,
  **Q: How exactly did attention go "from half to a third"?**, **Q: What is the "best variant"?** Answered with a per-step
  profile of all 36 layers (attention 51% → 35% of the time).
- **Q: Is there flash attention for PyTorch or MLX on Apple?** Both have fused attention kernels, but only for some head sizes,
  not 35. That is why padding heads to 64 helps.

## 3. Understanding ATD's three attentions

The owner's questions while learning how the model maps to GPU kernels, and what they settled:

- **Q: Why is the score matrix four times larger than Q, K, V?** Sequence length ÷ head size, 256 ÷ 64.
- **Q: Is a SIMD shuffle a swap or a copy, and doesn't a row maximum need two rounds?** A copy, then a compare; two rounds.
- **Q: How are a pixel's categories computed? Is it just cosine similarity? Is it full QKV attention?** **D (as settled):**
  dictionary attention is regular attention except that it is cross-attention (each pixel attends to 128 dictionary tokens),
  the score is a cosine (Q and K normalised), and the scale is learned per token. Its argmax is the pixel's category.
- **Q: Why can a group span two categories?** Groups have a fixed size of 256 so attention can run as one batch.
- **Q: Is there ANOTHER attention after grouping?** Yes: category attention is plain self-attention within each group of 256
  sorted pixels. It uses the categories; dictionary attention computes them.
- **Q: Is the intuition that each pixel looks at neighbours by place, at similar pixels, and at a global summary?** Yes.
- **Q: So three attentions with three different normalisations?** Yes. Only dictionary attention normalises Q and K, and each
  attention scales its scores differently.
- **Challenge (from the research):** "similar pixels from anywhere" is overstated. The stable sort keeps raster order, so large
  categories form row strips; layers use from 1 to 114 of the 128 categories; the learned category scale is 0.09–6.7.
- **Q: How much do the trained categories matter?** In the paper's ablations, grouping matters most; trained categories add only
  0.05–0.08 dB over a random dictionary.

## 4. The optimisation redo: method

- **Requirement: redo all optimisations from scratch.** Stack them one after another for the cumulative gain, and also apply
  each alone to the baseline (ablation).
- **D: the baseline is the official v1 code,** changed only enough to run. **Q: Does it actually work?** Yes, 28.58 dB on the
  parrot.
- **Requirement: each optimisation behind a feature flag**, stackable and runnable alone; prove or disprove that this is
  possible.
  - **D:** O1, O2, … are standard PyTorch; K1, K2, … are new kernels; B1, B2, … are explored and abandoned.
  - **Q: Which of them involve a new kernel?** None of the O's.
- **Q: What's the power supply?** The MacBook had been on a 30 W charger. **D:** benchmark only on the 96 W charger.
- **Measurement rules, as refined:**
  - "Report 3 runs" → **Q: "Why 15 times?"** → "I just want 5 measurements, with min and max."
  - **Q: Should we also report quality in dB for a fair comparison?** **D:** two quality columns. *vs baseline*: PSNR against
    the baseline's fp32 output, sort order replayed; passes at 90 dB fp32 and 55 dB fp16. *vs original*: free-running PSNR
    against the original parrot.
  - "Report only min/max, plus cumulative min/max for the stack."
  - **Q: "That O1 number is different from the doc??"** A second session drifted by up to 13%.
  - **D (final):** a warm-up, then 5 timed passes. Drop the fastest and slowest, and report min and max of the middle 3. Rerun if
    those 3 spread by more than 1%. Before and after are timed in one process with passes alternating, because separate
    processes drifted.
- **D:** a slower or neutral step is reported as measured and becomes a B only if the owner decides ("not yet" for O4, O6, O8).

## 5. O1–O10: standard PyTorch

| Flag | What it does | Alone | Stacked |
|---|---|---:|---:|
| O1 | fp16 with an fp32 island | 1.20× | 1.20× |
| O2 | category gather with `index_select` | 1.27× | 1.31× |
| O3 | category scatter with `index_copy_` | 1.07× | 1.12× |
| O4 | skip the empty padding copy | none | none |
| O5 | contiguous tokens after each block | 1.08× | 1.15× |
| O6 | shift mask built once, on the GPU | none | none |
| O7 | FFN without transposes | 1.04× | 1.02× |
| O8 | window bias and mask added in place | none | none |
| O9 | window attention through `scaled_dot_product_attention`, heads zero-padded to 64 | 1.07× | 1.20× |
| O10 | category attention the same way | 1.03× | 1.08× |

O1–O10 together: 14.84 → 5.34 s, 2.78×.

- **Q: Are the O fused kernels PyTorch's own, not custom?** Yes.
- **Q: Do the O's include padding? Did the official code already pad and make tensors contiguous?** The official code pads the
  image and the sorted pixels. Head padding (O9, O10) and the contiguous copy (O5) are new, and exact.

## 6. K1: fused window attention, and the investigation around it

- **Requirement: K1 alone first, measured alone and stacked.** One Metal kernel for all of window attention:
  - pixels read at their shifted positions, so no roll or window copies;
  - bias and mask computed from coordinates;
  - online softmax;
  - no head padding.

  Result: 1.19× alone, 1.13× stacked (4.68 s, 3.17×).
- **Requirement: K1.M, "uses the matmul on MLX".** **Q: How do you do matmul without it?** K1 uses plain multiply-add loops.
  **D:** K1.M uses Metal's 8 × 8 SIMD-group matrix instructions (what MLX's matmul uses). It was 1.31× slower than K1.
  - **Q: Does K1 tile for locality, or rely on the compiler? Which compiler?**
- **Challenge: "counter-intuitive, drill down".** Record every version (K1.M1, M2, …), analyse memory movement, padding and
  compiler flags, optimise M1 into M2 and on, and unit-test that every variant matches.
  - **D:** every version stays runnable as a flag. Every kernel is tested against a float64 reference built from the official
    code.
  - **Q: Do the M versions waste equal compute on padding?** Yes, all pad 35 → 40 channels (14%).
  - **Q: "So mystery unsolved?"** → three experiments:
    - on the M4, the matrix instructions run at about the ordinary multiply-add rate (7.75–7.89 vs 6.72–7.44 TFLOPS), so they
      were never going to be much faster;
    - M1 lost to register pressure;
    - fp16 matrix inputs (K1.M7) tie K1.
- **Q: Does K1 still pad? With less compute, shouldn't it be faster if the threads stay busy?** K1 does not pad, but it is
  limited by something other than arithmetic.
  - **Q: Are loading and computing pipelined?** No, not within a threadgroup; they overlap only across threadgroups.
  - Two or four queries per thread (K1.Q): all slower, so threadgroup-memory reads are not the limit; registers likely are.
- **Q: Can register use be optimised further?** → K1.R1, K1.R2, …. Telling the compiler the threadgroup size and keeping the
  query in fp16 each save about 2% of the kernel, but only 0.2% of the whole model; dropping the score array is 41% slower.
  K1 stays.
- **Visualisation requirement:** a path to the best time instead of a bar chart. The X axis advances only at a milestone;
  steps that did not help branch off as detours. Each step gets a legend line, "id: what it does – motivation", green if it
  helped the cumulative time and red if not.
  - **D:** a milestone is a step at least 1.5% faster in its paired measurement.

## 7. K2 and K3: the other two attentions

- **Requirement: K2, a fused kernel for the other attention. "I expect this to help, not hurt – prove/disprove."**
  - What it is: K1's core applied to category attention. It reads and writes pixels through the sort order, so the gather,
    padding copy, padded heads and scatter all go.
  - Proven: 1.06× stacked (4.68 → 4.42 s), 1.61× alone, and 1 GiB less memory.
  - **D:** with learned scales of 10–100, rounding grows with score size, so the fp32 test bar grows with the scale. The kernel
    must also be no worse than twice PyTorch's own error.
- **Requirement: K3.**
  - What it is: one pass for dictionary attention's scores (normalise, score, per-token scale, softmax and argmax). It hands the
    category ids to category attention, while the weighted sum stays a PyTorch matrix multiply.
  - Result: 1.06× stacked (4.42 → 4.19 s, 3.55× over the official code).
  - **D:** K3 computes in fp32 and rounds once, so near-ties between categories can fall the other way (0.11% of pixels). It may
    differ from float64 no more often than PyTorch's own fp16 computation does.

## 8. Why later kernels gain less, and K4

- **Question: why are K2's and K3's gains smaller than K1's?**
  - Answer: a kernel can only remove the time its step still takes, and the overhead in it. Window attention was the largest
    step, about 40% overhead (rolls, window copies, a 616 MB bias-and-mask tensor, heads padded from 35 to 64). Category
    attention had already been trimmed by O2, O3 and O10. Dictionary attention was small to begin with. In seconds, K2 and K3
    together saved about as much as K1 (0.49 against 0.63 s).
- **Requirement: K4.**
  - What it is: one pass for the FFN's middle (GELU, 5 × 5 depthwise convolution, bias, GELU, residual add); `fc1` and `fc2`
    stay matrix multiplies.
  - Result: the first version, one pixel per thread, was slower than PyTorch (8.8 against 8.0 ms). It was limited by the work
    per pixel, not memory. With 8 pixels per thread, the window slides in registers and a taller block shares its border, so
    the middle takes 4.0 ms. 1.03× stacked (4.18 → 4.05 s, 3.66× over the official code), 1.07× alone.
  - **D:** the fused part is also tested alone, because `fc1` and `fc2`'s rounding hid its errors in the whole-FFN test. That
    test found that adding the bias before the taps tripled the rounding error.

## 9. Repository decisions

- **The first-round code is retired:** `src/mlx`, `src/pytorch`, and the Mac mini and RTX 2080 Ti measurements (CUDA was
  redone; see section 10). The annotated model the tutorials explain moves to `docs/learning/code/atd.py`. `upscale.sh` runs the optimised
  model, with all flags the device supports, from one Python environment at the repository root.
- **Tests live in `tests/`** and pass or fail on thresholds instead of printing numbers. Each test is checked by breaking
  the code on purpose.
- **Generated images (`out/`) are not kept** in git.
- **License: BSD 3-Clause.** The three files that come from the official ATD code stay under its Apache 2.0 license, listed
  in `NOTICE`.
- **Requirement: a tutorial on writing custom kernels on Apple Silicon,** from how PyTorch takes the source to how it runs,
  with the tools, illustrated with a dot product: `docs/learning/metal_kernel_tutorial.md`.

## 10. CUDA

- **Requirement: repeat the process on the GPU server with CUDA.** Reuse the steps common to both GPUs. Where a step is specific
  to Metal, write a CUDA variant named `<id>-C`. Don't regress the Metal code or the MacBook numbers.
  - **D:** O1 to O10 only call PyTorch, so they are reused unchanged. K1 to K4 become K1-C to K4-C, CUDA C++ kernels with the
    same design, signatures and tests, compiled on first use by `load_inline`. The model's K branches only choose the module.
  - **D:** O9 and O10 get variants too. A probe showed that on SM 7.5, where flash attention is not built, the memory-efficient
    kernel takes heads padded to 40 about 17% faster than heads padded to 64. So O9-C and O10-C pad to 40.
  - **D:** the same tile and method as on the MacBook: one script runs every pair and quality check, with nothing else on the GPU.
- **Result: 6.38 → 1.61 s, 3.95× faster** (O1 to O10 alone: 1.96 s, 3.26×), at 64.9 dB against the official output.
- **What differs from Metal:**
  - The gather fixes (O2, O3), large on the Apple GPU, change nothing on CUDA.
  - The layout fixes are worth 1.29× (O5) and 1.38× (O7), and building the mask once (O6) counts (1.04×).
  - K2-C and K3-C are correct but gain under 1.5% stacked. Little was left of category attention after O10-C, and K3-C saves 16 ms,
    about 1% of the time (dictionary attention is about 3% of it).
  - **D (owner):** keep them in the stack and the default flags, shown in red on the chart as steps that do not help.
- **Q:** the whole-FFN test failed on CUDA in fp32: K4-C's error was 2.3× PyTorch's.
  - Answer: O7's channels-first matrix multiplies alone give the same error on CUDA, where the library picks a different
    algorithm for that layout.
  - **D:** on CUDA the bar is twice the larger of PyTorch's errors in the two layouts; the Metal test is unchanged.
- **No regression:** the Mac tests pass, the MacBook charts are regenerated byte for byte, and the K4 pair on the MacBook
  repeats (4.184 → 4.048 s, against 4.182 → 4.051 s).

## Standing rules

- Apple performance numbers come only from the M4 Pro MacBook on its 96 W charger; CUDA numbers from the RTX 2080 Ti with
  nothing else on the GPU. Every raw number, including disturbed runs, is kept.
- Every flag runs alone and stacked. Nothing is dropped for being slower without the owner's decision.
- Every kernel is checked against the official code in float64, and on the whole image, an odd size (97 × 121) and batch 2.
  A deliberately broken input must fail.
- A prediction ("this will help") is tested by measurement, and the result is reported either way.
