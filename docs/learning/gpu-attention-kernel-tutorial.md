# GPU Kernel Programming Through Attention

This builds on [GPU Kernel Programming Through Matrix Multiplication](gpu-matrix-multiplication-tutorial.md): read that first. Everything
there carries over unchanged. This tutorial covers only what attention adds: chaining two matrix multiplications without storing the
result in between, and the **online softmax** that makes it possible.

The kernel described here is the one both MLX and PyTorch run on Apple GPUs (PyTorch's is a port of MLX's). The worked example is one
sequence of 256 tokens and one head of 64 channels, in fp16. How ATD uses this kernel, and where it fits badly, is the next tutorial:
[ATD on the Attention Kernel](gpu-attention-kernel-atd-tutorial.md).

## Overview

### 1. Attention is two matrix multiplications

![S = Q·Kᵀ is 256 × 256; P·V brings it back to 256 × 64](charts/attn-01-two-matmuls.png)

For each sequence and head: scores S = Q·Kᵀ (scaled, plus an optional mask or bias); weights P = softmax of each row of S; output
O = P·V. Q, K and V come from linear layers run before the kernel (FAQ 2).

**The problem is S.** It is 4 times larger than Q, K, V or O (FAQ 1), and written-out attention stores it, reads it back, stores P and
reads P again.

**A fused kernel computes O without ever storing S.**

### 2. What carries over from matrix multiplication

| Matrix multiplication | Attention kernel |
|---|---|
| Work follows output ownership | A threadgroup owns 32 rows of O for one sequence and head (8 threadgroups per sequence and head); each SIMD-group owns 8 rows |
| Slice the inner dimension, accumulate | Slice the **keys**: 8 blocks of 32 |
| Load tiles into shared memory | Q once (4.5 KiB), then each K and V block (5 KiB, shared by turns): under a third of 32 KiB |
| 8 × 8 matrix hardware | Both Q·Kᵀ and P·V |

The new part is what happens to each block's scores:

![Q is loaded once; K and V blocks of 32 keys are loaded in turn; S lives only in registers](charts/attn-02-key-blocks.png)

```python
O = zeros(32, 64)
for kb in range(8):                      # 8 blocks of 32 keys
    load K[kb], V[kb] into shared memory
    S = Q @ K[kb].T * scale + mask[kb]   # 32 × 32, in registers
    P = ...softmax of S...               # the problem: see step 3
    O += P @ V[kb]                       # P is used straight from registers, then discarded
store(O)
```

The first multiply's result feeds the second without leaving the registers. Only O, one 32 × 64 tile, is ever written.

### 3. The catch: softmax needs the whole row

A matrix-multiply sum can be split into parts and added up. Softmax cannot, at first sight: every weight is divided by the sum over **all**
keys, and the scores are shifted by the row's maximum so `exp` does not overflow. Both are known only after the last block.

The fix is to keep three running values per query row: the maximum so far `m`, the sum so far `l`, and the unnormalised output `o`. When a
later block brings a larger maximum, multiply the old `l` and `o` by `exp(m_old − m_new)`. At the end, divide `o` by `l`.

![Worked example: scores 1, 3 then 2, 5 give exactly softmax(1, 3, 2, 5)](charts/attn-03-online-softmax.png)

This is **online softmax**, and it is the core of FlashAttention. The result is exact, not an approximation.

### 4. Between the two multiplies: row operations across threads

![Q·Kᵀ on matrix hardware, add the mask, update the softmax, P·V on matrix hardware](charts/attn-04-block-steps.png)

Steps 1 and 4 are matrix multiplies as before. Steps 2 and 3 are new: per-thread arithmetic on the scores the threads already hold,
plus a maximum and a sum along each row. In each 8 × 8 tile, a row's 8 scores are held by 4 lanes, 2 each, so the lanes exchange values
with two SIMD shuffles (FAQ 3 of the matrix-multiplication tutorial), register to register:

![Lanes 0, 1, 8 and 9 hold row 0; two shuffle_xor exchanges give all four the row maximum](charts/attn-05-row-reduce.png)

FAQ 3 below walks through the instructions.

### 5. Which head sizes have a kernel

The head size is the inner dimension of Q·Kᵀ, cut into 8-wide hardware tiles, and each size is a separately compiled kernel. So it must be
a multiple of 8 **and** on the library's list:

| Library | Fused head sizes |
|---|---|
| MLX 0.32.5 | 64, 72, 80, 96, 128, 192, 256 |
| PyTorch 2.14.1 | 32, 64, 72, 80, 96, 128, 256 |

Any other size falls back to written-out attention: the call still works, it is just not fused. Padding the heads with zeros up to a
listed size gives the same result, at the cost of the extra multiplies.

This is the progression beyond matrix multiplication: two chained multiplies → online softmax → row reductions by shuffle → never storing
the scores.

---

## FAQ

### 1. Why is the score matrix exactly 4 times larger than Q, K, V or O?

Because of the example's shapes. Q, K, V and O are 256 tokens × 64 channels, and S is 256 queries × 256 keys:

(256 × 256) / (256 × 64) = 256 / 64 = **4**

So the ratio is not fixed: it is sequence length ÷ head size. A language model with 4,096 tokens and 128 channels has 32×, which is why
fused attention matters most for long sequences.

### 2. Don't Q, K and V need their own matrix multiplications first?

Yes. Each is the input tokens times a learned weight matrix, Q = X·W_Q, K = X·W_K, V = X·W_V, usually done as one linear layer with the
three weight matrices side by side. After attention, the output goes through one more linear layer, the output projection.

These are plain matrix multiplications, the subject of the first tutorial, and run as separate kernels before and after attention. The
attention kernel starts from Q, K and V already in memory.

### 3. Is a shuffle a swap or a copy, and how do the lanes end up with the row maximum?

**A copy.** `simd_shuffle_xor(m, mask)` makes every lane read register `m` of lane `(its own number) XOR mask` into a new register of its
own. Nothing is overwritten: each lane keeps its own `m`. It looks like a swap only because XOR pairs lanes both ways: lane 0 reads lane 1
while lane 1 reads lane 0, in the same instruction. The copy goes register to register, with no shared memory and no barrier.

**Then a compare.** The shuffle only moves data; taking the larger value is a separate, ordinary instruction each lane runs on its own two
registers. With example scores:

| Instruction | Lane 0 | Lane 1 | Lane 8 | Lane 9 |
|---|---|---|---|---|
| max of my own 2 scores | max(3, 7) = 7 | max(2, 5) = 5 | max(9, 1) = 9 | max(4, 6) = 6 |
| `simd_shuffle_xor(m, 1)`: copy | 5 from lane 1 | 7 from lane 0 | 6 from lane 9 | 9 from lane 8 |
| max(mine, copied) | 7 | 7 | 9 | 9 |
| `simd_shuffle_xor(m, 8)`: copy | 9 from lane 8 | 9 from lane 9 | 7 from lane 0 | 7 from lane 1 |
| max(mine, copied) | **9** | **9** | **9** | **9** |

**Two rounds are enough**, because each round doubles how many lanes a lane has heard from: itself, then 2, then all 4. The code, shortened
from `row_reduce` in MLX's `mma.h`:

```cpp
T thr = Op::apply(v.x, v.y);                       // compare my own 2 scores
T q   = Op::apply(thr, simd_shuffle_xor(thr, 1));  // copy lane ^ 1's result, compare: 4 scores covered
T s   = Op::apply(q,   simd_shuffle_xor(q, 8));    // copy lane ^ 8's result, compare: all 8
running = Op::apply(running, s);                   // fold into the row's running max (or sum)
```

`Op` is max for the row maximum and plus for the row sum. The kernel does this once per 8 × 8 tile, 4 tiles per block of 32 keys, so a
block's row maximum takes 8 shuffles.

---

### References

- [MLX `steel_attention.h`](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h) and [`steel_attention.metal`](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.metal), v0.32.5
- [PyTorch `PrefillAttention.h`](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/mps/kernels/PrefillAttention.h) and [`Attention.mm`](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/mps/operations/Attention.mm), v2.14.1
- [Dao et al., FlashAttention (2022)](https://arxiv.org/abs/2205.14135)
- [Milakov and Gimelshein, Online normalizer calculation for softmax (2018)](https://arxiv.org/abs/1805.02867)

The charts are explanatory sketches drawn by [`charts/make_attention_charts.py`](charts/make_attention_charts.py).
