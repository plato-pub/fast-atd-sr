# Measurements: MacBook Pro, Apple M4 Pro

**This is the project's benchmark machine for Apple silicon.** Every Metal performance number in this project is measured
here; the CUDA numbers are in [nvidia-rtx-2080-ti.md](nvidia-rtx-2080-ti.md). This file keeps
all of them, including runs later found to be flawed, which are marked. What each number means for the project is in
[optimizations.md](../performance/optimizations.md). Measurements from the first round of work, before the redo from the
official code, have been removed, except the peak rates.

## Machine

Full spec, including GPU limits and power: [apple-m4-pro-macbook-pro-spec.md](../hardware/apple-m4-pro-macbook-pro-spec.md).

| | |
|---|---|
| Model | MacBook Pro (Mac16,7) |
| Chip | Apple M4 Pro: 14 CPU cores (10 performance, 4 efficiency), **20 GPU cores**, Metal 3 |
| Memory | 48 GB unified (shared by CPU and GPU) |
| OS | macOS 15.7.4 |
| Python | 3.12.14 |
| PyTorch | 2.14.1 (MPS) |

**Conditions:** lid closed, on mains power (charging), no other jobs (1-minute load 0.4–2.4, system processes only). Over one
long session the same run slowed by about 6% (7.84 → 8.32 s), probably from heat with the lid closed. Speedups measured
within one session are therefore more reliable than times compared across sessions.

Scripts are in `src/fast/` and `src/official/`, run with the project's `.venv`; on this machine the working copy is
`~/fast-atd-sr`, which also keeps the logs. The logs are not published; every number from them is in this file.

## Workloads

| Name | What |
|---|---|
| Tile | 448×448 from `samples/knitter_input.png`: rows 200–647, columns 150–597. 200,704 pixels, 784 windows of 256 |

Quality columns are defined in [optimizations.md](../performance/optimizations.md): agreement with the official fp32 output,
sort order forced ([why](../learning/atd-reading-notes.md#5-numerical-behaviour)), with bars of 90 dB fp32 and 55 dB fp16.

## Whole model

### Tile, regression check after the CUDA work

[`src/fast/bench_pair.py`](../../src/fast/bench_pair.py), after the CUDA variants were added to the shared code (`atd_arch.py`,
`common.py`, the tests): the Metal path must be unchanged. On the 96 W adapter, AC power, no other jobs. The tests passed before
each pair.

| Pair | Side | Warm-up | Timed runs, s | Middle 3 min | Middle 3 max | Spread |
|---|---|---:|---|---:|---:|---:|
| K4 stack | before O1-O10,K1,K2,K3 | 4.31 s | 4.184, 4.184, 4.184, 4.185, 4.185 | 4.184 | 4.185 | 0.0% |
| K4 stack | after O1-O10,K1,K2,K3,K4 | 4.15 s | 4.048, 4.049, 4.049, 4.048, 4.048 | 4.048 | 4.049 | 0.0% |
| K1-K4 on O1-O10 | before O1-O10 | 5.47 s | 5.309, 5.307, 5.308, 5.309, 5.310 | 5.308 | 5.309 | 0.0% |
| K1-K4 on O1-O10 | after O1-O10,K1,K2,K3,K4 | 4.15 s | 4.049, 4.050, 4.050, 4.051, 4.052 | 4.050 | 4.051 | 0.0% |

- Ratios of medians 0.968 and 0.763. The stack's 4.050–4.051 s matches the 4.051–4.052 s in
  [optimizations.md](../performance/optimizations.md#k4-fused-ffn-middle): no regression.

### Tile, official code: the baseline for the redo

[`src/official/bench.py`](../../src/official/bench.py): the official ATD v1 code ([`src/official/atd_arch.py`](../../src/official/atd_arch.py),
only its imports changed), official ×4 settings, whole 448×448 tile, one warm-up run then 5 timed runs, each in a fresh process.
96 W charger, battery charging (35–36%), lid closed, no other jobs. Logs on this machine: `baseline-fp32-a.log`,
`baseline-fp32-b.log`, `baseline-fp32-c.log`, `baseline-fp16.log`.

| Run | Warm-up | Timed runs, s | Median |
|---|---:|---|---:|
| fp32, a | 15.59 s | 14.787, 14.790, 14.829, 14.895, 14.812 | **14.81 s** |
| fp32, b | 14.96 s | 14.883, 14.898, 14.907, 14.909, 14.902 | **14.90 s** |
| fp32, c (the one reported in [optimizations.md](../performance/optimizations.md#baseline)) | 14.91 s | 14.818, 14.837, 14.837, 14.844, 14.844 | **14.84 s** |
| fp16 (`model.half()`, as the official code would) | | fails | |

- **fp32:** output 1,792 × 1,792, all values finite, and a clean enlargement by eye. GPU memory held by the driver 10.0–10.3 GiB.
  The three sessions agree within 0.6%, and each session's 5 times within 0.8%.
- **fp16 does not run at all.** The shift mask is built in fp32 and added to fp16 scores, which promotes them to fp32; the next
  matrix multiply then fails with "Expected arguments of same type but got Float and Half". This comes before the known overflow in
  the last block (O1 fixes both).

### Tile, O1: fp16 with an fp32 island

Before: [`src/official/bench.py`](../../src/official/bench.py) (log `o1-before.log`). After:
[`src/fast/bench.py`](../../src/fast/bench.py) `--opt O1`, about two minutes later (printed to the terminal, not logged; the first
attempt failed on a wrong path in the run command). Same conditions as the baseline; battery 46–48%, charging.

| Run | Warm-up | Timed runs, s | Min | Max |
|---|---:|---|---:|---:|
| Baseline, fp32 | 15.01 s | 14.780, 14.814, 14.824, 14.837, 14.827 | 14.780 | 14.837 |
| O1 | 12.39 s | 12.434, 12.443, 12.324, 12.322, 12.321 | 12.321 | 12.443 |

GPU memory held by the driver: 10.0 GiB before, 5.3 GiB after. O1 output: all finite, 65.1 dB against the baseline's fp32 output
with the sort order forced.

### Tile, O2: category gather with `index_select`

[`src/official/bench.py`](../../src/official/bench.py) for the baseline, [`src/fast/bench.py`](../../src/fast/bench.py) for the
rest. Battery 59–66%, charging on the 96 W adapter. Logs on this machine: `o2-*.log` (first session), `o2b-*.log` (second).

**Second session, 3 timed runs each: the one reported** in [optimizations.md](../performance/optimizations.md#o2-category-gather-with-index_select).

| Run | Warm-up | Timed runs, s | Min | Max | vs baseline |
|---|---:|---|---:|---:|---:|
| Baseline, fp32 | 14.94 s | 14.819, 14.831, 14.831 | 14.819 | 14.831 | identical |
| O2 alone | 11.91 s | 11.776, 11.683, 11.685 | 11.683 | 11.776 | identical |
| O1 (stack before O2) | 12.54 s | 12.427, 12.467, 12.466 | 12.427 | 12.467 | 65.1 dB |
| O1 + O2 | 9.45 s | 9.471, 9.476, 9.494 | 9.471 | 9.494 | 65.1 dB |

**First session, 5 timed runs each: not used**, because the two fp16 runs were disturbed. O1 spread over 1.9 s and was 1–3 s slower
than in the O1 measurement half an hour earlier and in the second session; O1 + O2 drifted steadily downward. The fp32 runs were
steady. No thermal or performance warning was recorded and no other job was running; the cause is unknown and it did not recur.

| Run | Warm-up | Timed runs, s | Min | Max |
|---|---:|---|---:|---:|
| Baseline, fp32 | 14.96 s | 14.818, 14.851, 14.871, 14.873, 14.878 | 14.818 | 14.878 |
| O2 alone | 11.95 s | 11.693, 11.719, 11.736, 11.760, 11.752 | 11.693 | 11.760 |
| O1 (**disturbed**) | 12.78 s | 13.472, 14.185, 14.733, 15.328, 14.991 | 13.472 | 15.328 |
| O1 + O2 (**disturbed**) | 10.12 s | 10.195, 10.039, 9.898, 9.765, 9.676 | 9.676 | 10.195 |

### K4, fused FFN middle

Step alone, [`src/fast/bench_k4.py`](../../src/fast/bench_k4.py) (convffn of block 1, layer 1 of O1–O10 on the tile, fp16; 30
rounds alternating; medians [middle half]). First version (one pixel per thread), two runs: O7 middle 8.08 ms [8.07–8.08] and
8.01 ms [8.00–8.02]; one pixel per thread 8.30 ms [8.29–8.30] (taps read straight from threadgroup memory) and 8.77 ms
[8.75–8.77] (the same through the register window, = K4.V0). With pixels per thread, final run (`bench-k4-final.log`): O7 FFN 25.28 ms
[25.27–25.30], K4 FFN 21.25 ms [21.24–21.26]; fc1 9.28, GELU 1.64, convolution and GELU 4.62, fc2 8.59 ms; O7 middle 8.04 ms
[8.04–8.06]; K4 (8 pixels per thread) 4.03 ms [4.03–4.04]; K4.V0 8.76, V1 (2) 4.84, V2 (4) 4.17, V3 (8) 4.02, V4 (8, fast
`exp`) 4.03, V5 (4, fast `exp`) 4.17, V6 (16) 4.65, V7 (7) 4.08, V8 (14) 3.96 ms. Largest FFN output difference against O7
1.95e-3 (peak 2.50).

Whole model, [`src/fast/bench_pair.py`](../../src/fast/bench_pair.py), mains power, charged:

- O1–O10,K1,K2,K3 4.181, 4.182, 4.185, 4.183, 4.185 s; O1–O10,K1,K2,K3,K4 4.049, 4.052, 4.051, 4.052, 4.052 s;
  middle 3: 4.182–4.185 against 4.051–4.052 s; medians 0.969.
- Official code 14.896, 14.884, 14.887, 14.933, 14.975 s; K4 13.909, 13.911, 13.949, 13.960, 14.015 s; middle 3:
  14.887–14.933 against 13.911–13.960 s; medians 0.936.
- Tile quality (`bench.py --runs 1`): K4 alone 9.0 GiB, 140.8 dB; O1–O10,K1,K2,K3 and O1–O10,K1–K4 both 4.2 GiB, 65.1 dB.
  Parrot (`check.py`, this machine): K4 alone 144.1 dB, 28.58 dB; stacked 68.6 dB, 28.57 dB (official 28.58 dB).

### Metal dot product, the tutorial example

[`docs/learning/code/metal_dot.py`](../learning/code/metal_dot.py), 16.8 million elements, 20 calls each after a warm-up:
torch.dot 0.66 ms (203 GB/s), error 0.0000; dot_atomic 0.92 ms (146 GB/s), error 0.0491; dot_simd 0.55 ms (246 GB/s), error
0.0076; dot_tg 0.56 ms (242 GB/s), error 0.0000. fp16 inputs: torch.dot 0.39 ms, error 0.41 (result rounded to fp16);
dot_tg 0.29 ms, error 0.0008 (fp32 sum).

### K3, fused dictionary attention scores

Step alone, [`src/fast/bench_k3.py`](../../src/fast/bench_k3.py) (attn_atd of block 1, layer 1 of O1–O10 on the tile, fp16, argmax
included; 30 rounds alternating), two runs: O path 12.87 ms [12.84–12.93], 12.90 ms [12.84–12.93]; K3 6.41 ms [6.37–6.43],
6.41 ms [6.39–6.43]; scores only, O path 9.65 ms twice, K3 kernel 2.95 ms, 2.96 ms. Differences: output 9.8e-4 (peak 1.31),
weights 6.1e-5, category ids at 0.111% of pixels.

Whole model, [`src/fast/bench_pair.py`](../../src/fast/bench_pair.py), mains power, charged:

- O1–O10,K1,K2 4.416, 4.418, 4.420, 4.417, 4.422 s; O1–O10,K1,K2,K3 4.184, 4.185, 4.185, 4.186, 4.185 s; middle 3:
  4.417–4.420 against 4.185–4.185 s; medians 0.947.
- Official code 14.836, 14.830, 14.863, 14.882, 14.922 s; K3 14.581, 14.583, 14.627, 14.656, 14.690 s; middle 3:
  14.836–14.882 against 14.583–14.656 s; medians 0.984.
- Tile quality (`bench.py --runs 1`): K3 alone 10.0 GiB, 140.7 dB; O1–O10,K1,K2,K3 4.2 GiB, 65.1 dB. Parrot (`check.py`, Mac
  mini): K3 alone 144.1 dB, 28.58 dB; stacked 68.5 dB, 28.59 dB. Edge test 97 × 121: alone 142.5 dB (batch 1), 138.9 dB (batch 2);
  stacked 66.6 dB, 66.0 dB.

### K2, fused category attention

Step alone, [`src/fast/bench_k2.py`](../../src/fast/bench_k2.py) (attn_aca of block 1, layer 1 of O1–O10 on the tile, fp16; 30
rounds alternating), two runs: O path 30.23 ms [30.22–30.25], 30.24 ms [30.23–30.26]; K2 22.98 ms [22.95–23.02], 22.99 ms
[22.96–23.00]. Largest output difference 4.9e-4 (peak 0.51).

Whole model, [`src/fast/bench_pair.py`](../../src/fast/bench_pair.py), mains power, charged:

- O1–O10,K1 4.676, 4.676, 4.677, 4.680, 4.681 s; O1–O10,K1,K2 4.420, 4.421, 4.421, 4.423, 4.424 s; middle 3:
  4.676–4.680 against 4.421–4.423 s; medians 0.945.
- Official code 14.899, 14.916, 14.964, 15.125, 14.980 s; K2 9.290, 9.274, 9.330, 9.307, 9.324 s; middle 3:
  14.916–14.980 against 9.290–9.324 s; medians 0.622.
- Tile quality (`bench.py --runs 1`): K2 alone 10.0 GiB, 140.8 dB; O1–O10,K1,K2 4.2 GiB, 65.1 dB. Parrot (`check.py`, Mac mini):
  K2 alone 144.0 dB, 28.58 dB; stacked 68.6 dB, 28.57 dB. Edge test 97 × 121: alone 142.4 dB (batch 1), 138.9 dB (batch 2);
  stacked 66.5 dB, 66.0 dB.

### Window-attention kernels alone, K1.R versions, and K1.R5 in the model

[`src/fast/bench_kernel.py`](../../src/fast/bench_kernel.py), two runs back to back, twice (`kbench-11` to `kbench-14`); medians
of 30 rounds. `max_threads_per_threadgroup` of the fp16 kernel: K1 1024, K1.R1 256.

| Variant | Session 1, run 1 | Run 2 | Session 2, run 1 | Run 2 |
|---|---:|---:|---:|---:|
| K1 | 18.04 ms | 18.05 ms | 18.05 ms | 18.05 ms |
| K1.R1 | 17.72 ms | 17.71 ms | 17.71 ms | 17.73 ms |
| K1.R2 | 25.41 ms | 25.41 ms | 25.40 ms | 25.41 ms |
| K1.R3 | 17.68 ms | 17.68 ms | 17.67 ms | 17.68 ms |
| K1.R4 | 20.11 ms | 20.11 ms | 20.10 ms | 20.11 ms |
| K1.R5 | | | 17.71 ms | 17.71 ms |
| K1.M7 | 17.69 ms | 17.70 ms | 17.71 ms | 17.70 ms |

Whole model, [`src/fast/bench_pair.py`](../../src/fast/bench_pair.py), mains power, charged:

- O1–O10,K1 4.681, 4.685, 4.684, 4.685, 4.684 s; O1–O10,K1.R5 4.671, 4.673, 4.674, 4.671, 4.674 s; middle 3: 4.684–4.685
  against 4.671–4.674 s; medians 0.998.
- Official code 14.892, 14.932, 14.954, 15.018, 15.049 s; K1.R5 12.819, 12.835, 12.850, 12.901, 12.909 s; middle 3: 14.932–15.018
  against 12.835–12.901 s; medians 0.859.
- Tile quality (`bench.py --runs 1`): K1.R5 alone 9.0 GiB, 140.8 dB; O1–O10,K1.R5 5.2 GiB, 65.1 dB. Parrot (`check.py`, Mac mini):
  28.58 dB alone, 28.57 dB stacked, 68.6 dB against the baseline stacked, 144.0 dB alone.

### Window-attention kernels alone, K1.Q variants

[`src/fast/bench_kernel.py`](../../src/fast/bench_kernel.py), two runs back to back each time; medians of 30 rounds.

| Variant | Run 1 | Run 2 |
|---|---:|---:|
| K1 | 18.04 ms | 18.05 ms |
| K1.Q1 (QPT 1, key blocks of 32) | 34.37 ms | 34.37 ms |
| K1.Q2 (QPT 2, blocks of 16) | 41.89 ms | 41.88 ms |
| K1.Q2b8 (QPT 2, blocks of 8) | 36.03 ms | 36.02 ms |
| K1.Q4 (QPT 4, blocks of 8) | 261.49 ms | 261.54 ms |
| K1.Q4b4 (QPT 4, blocks of 4) | 311.25 ms | 311.44 ms |
| K1.Q2h (2 queries, K1's style, blocks of 16) | 70.11 ms | 70.04 ms |
| K1.Q2h32 (blocks of 32) | 49.25 ms | 49.19 ms |
| K1.Q2h8 (blocks of 8) | 60.76 ms | 60.82 ms |
| K1.M7 | 17.71 ms | 17.71 ms |

An earlier pair of runs (`kbench-5.log`, `kbench-6.log`) was made while the general rewrite had replaced K1 itself: K1 34.45 ms,
identical to K1.Q1; K1 was then restored (`kbench-7.log` onward: 18.04 ms). In these runs the O9 path read 51.6–57.4 ms, against
46.0 ms earlier; it shifts with what else runs in the rounds.

### Window-attention kernels alone, K1 and K1.M1 to K1.M7, second session

[`src/fast/bench_kernel.py`](../../src/fast/bench_kernel.py), two runs back to back (`kbench-3.log`, `kbench-4.log`), with K1's
"without" variants and K1.M7 added to the rounds. Median of 30 rounds, and the range of the middle half.

| Variant | Run 1 | Run 2 |
|---|---:|---:|
| O9 path (O1–O10) | 46.04 ms (46.02–46.07) | 46.12 ms (46.10–46.15) |
| K1 | 18.03 ms (18.01–18.04) | 18.02 ms (18.02–18.04) |
| K1 without Q Kᵀ | 12.05 ms | 12.05 ms |
| K1 without P V | 16.84 ms | 16.84 ms |
| K1 without softmax | 17.37 ms | 17.36 ms |
| K1 without all three | 2.65 ms | 2.65 ms |
| K1.M1 | 66.52 ms (66.24–66.84) | 66.34 ms (66.07–66.74) |
| K1.M1 without Q Kᵀ | 20.93 ms | 20.91 ms |
| K1.M1 without P V | 70.00 ms | 70.05 ms |
| K1.M1 without softmax | 63.84 ms | 63.68 ms |
| K1.M1 without all three | 25.08 ms | 25.09 ms |
| K1.M2 | 66.87 ms | 66.64 ms |
| K1.M3 | 25.67 ms | 25.66 ms |
| K1.M3 without Q Kᵀ | 21.32 ms | 21.34 ms |
| K1.M3 without P V | 19.54 ms | 19.51 ms |
| K1.M3 without softmax | 21.25 ms | 21.27 ms |
| K1.M3 without all three | 11.55 ms | 11.50 ms |
| K1.M4 | 25.15 ms | 25.15 ms |
| K1.M5 | 27.54 ms (27.39–27.73) | 27.51 ms (27.37–27.69) |
| K1.M6 | 27.55 ms | 27.50 ms |
| K1.M7 | 17.69 ms (17.66–17.74) | 17.70 ms (17.66–17.73) |

### Raw arithmetic rate

[`src/fast/bench_rate.py`](../../src/fast/bench_rate.py), two runs (`rate-1.log`, `rate-2.log`), identical to the shown precision.
524,288 threads in groups of 256; each thread or SIMD group runs 2,048 iterations over 8 independent accumulators.

| Kernel | Time | Rate |
|---|---:|---:|
| 8 × 8 matrix multiply, fp32 | 35.47 ms | 7.75 TFLOPS |
| 8 × 8 matrix multiply, fp16 | 34.83 ms | 7.89 TFLOPS |
| 8 × 8 matrix multiply, fp16 in, fp32 accumulate | 35.46 ms | 7.75 TFLOPS |
| fused multiply-add, fp32 | 20.45 ms | 6.72 TFLOPS |
| fused multiply-add, fp16 | 18.47 ms | 7.44 TFLOPS |

### Tile, K1.M7, whole model, paired

| Pair | Side | Warm-up | Timed runs, s | Middle 3 min | Middle 3 max | Spread |
|---|---|---:|---|---:|---:|---:|
| K1.M7 stack | before O1–O10, K1 | 4.83 s | 4.682, 4.683, 4.687, 4.691, 4.690 | 4.683 | 4.690 | 0.2% |
| K1.M7 stack | after O1–O10, K1, K1.M7 | 4.79 s | 4.674, 4.679, 4.679, 4.681, 4.680 | 4.679 | 4.680 | 0.0% |
| K1.M7 alone, first run (flagged, over 1%) | before base | 15.07 s | 14.944, 14.951, 15.011, 15.158, 15.201 | 14.951 | 15.158 | 1.4% |
| K1.M7 alone, first run (flagged, over 1%) | after K1.M7 | 13.00 s | 12.984, 12.972, 13.078, 13.132, 13.076 | 12.984 | 13.078 | 0.7% |
| K1.M7 alone, rerun | before base | 15.51 s | 14.931, 14.932, 14.930, 14.935, 14.929 | 14.930 | 14.932 | 0.0% |
| K1.M7 alone, rerun | after K1.M7 | 13.00 s | 12.987, 12.981, 12.983, 12.980, 12.986 | 12.981 | 12.986 | 0.0% |

O1–O10 with K1.M7: GPU memory 5.2 GiB, 65.1 dB against the baseline on the tile.

### Window-attention kernels alone, K1 and K1.M1 to K1.M6

[`src/fast/bench_kernel.py`](../../src/fast/bench_kernel.py), run twice back to back (`kbench-1.log`, `kbench-2.log` in the working
copy's root): one shifted layer (block 1, layer 2) of the O1–O10 model on the tile, fp16; every variant timed once per round, in
turn, 30 rounds; median, and the range of the middle half of the 30.

| Variant | Run 1 | Run 2 |
|---|---:|---:|
| O9 path (O1–O10) | 46.02 ms (46.00–46.04) | 46.08 ms (46.07–46.11) |
| K1 | 18.02 ms (18.01–18.03) | 18.02 ms (18.01–18.03) |
| K1.M1 | 61.33 ms (61.14–61.57) | 61.28 ms (61.12–61.43) |
| K1.M1 without Q Kᵀ | 20.89 ms | 20.92 ms |
| K1.M1 without P V | 69.49 ms | 69.48 ms |
| K1.M1 without softmax | 59.54 ms | 59.45 ms |
| K1.M1 without all three | 20.29 ms | 20.24 ms |
| K1.M2 | 61.47 ms | 61.40 ms |
| K1.M3 | 25.60 ms | 25.66 ms |
| K1.M4 | 25.07 ms | 25.07 ms |
| K1.M5 | 23.82 ms (23.56–24.06) | 23.76 ms (23.60–23.92) |
| K1.M6 | 23.78 ms | 23.72 ms |
| K1.M3 without Q Kᵀ | 21.32 ms | 21.30 ms |
| K1.M3 without P V | 18.68 ms | 18.70 ms |
| K1.M3 without softmax | 21.22 ms | 21.23 ms |
| K1.M3 without all three | 8.61 ms | 8.55 ms |

Earlier runs of the same script that timed each variant in its own block, one after another, drifted by up to 15% (K1.M5 20.8 ms
in one, 23.8 ms in another); they are not used.

### Tile, K1.M5, whole model, paired

| Pair | Side | Warm-up | Timed runs, s | Middle 3 min | Middle 3 max | Spread |
|---|---|---:|---|---:|---:|---:|
| K1.M5 stack | before O1–O10, K1 | 4.84 s | 4.687, 4.690, 4.699, 4.694, 4.692 | 4.690 | 4.694 | 0.1% |
| K1.M5 stack | after O1–O10, K1, K1.M5 | 5.00 s | 4.896, 4.901, 4.898, 4.900, 4.898 | 4.898 | 4.900 | 0.0% |
| K1.M5 alone | before base | 15.08 s | 14.939, 14.940, 14.991, 15.063, 15.043 | 14.940 | 15.043 | 0.7% |
| K1.M5 alone | after K1.M5 | 12.98 s | 12.979, 13.032, 13.057, 13.083, 13.061 | 13.032 | 13.061 | 0.2% |

### Tile, K1.M1: fused window attention on the matrix units, paired

[`src/fast/bench_pair.py`](../../src/fast/bench_pair.py). Battery 100%, charged, on the 96 W adapter. Logs on this machine:
`pair-K1M-stack.log`, `pair-K1M-alone.log`, `k1m-mem-*.log`.

| Pair | Side | Warm-up | Timed runs, s | Middle 3 min | Middle 3 max | Spread |
|---|---|---:|---|---:|---:|---:|
| K1.M stack | before O1–O10, K1 | 4.82 s | 4.678, 4.681, 4.681, 4.683, 4.681 | 4.681 | 4.681 | 0.0% |
| K1.M stack | after O1–O10, K1, K1.M | 6.39 s | 6.129, 6.128, 6.129, 6.130, 6.131 | 6.129 | 6.130 | 0.0% |
| K1.M alone | before base | 14.99 s | 14.860, 14.862, 14.870, 14.862, 14.862 | 14.862 | 14.862 | 0.0% |
| K1.M alone | after K1.M | 13.99 s | 13.951, 13.964, 13.951, 13.958, 13.961 | 13.951 | 13.961 | 0.1% |

GPU memory and tile quality: K1.M alone 9.7 GiB, 140.8 dB; O1–O10 with K1.M 5.2 GiB, 65.1 dB.

### Tile, K1: fused window attention, paired

[`src/fast/bench_pair.py`](../../src/fast/bench_pair.py). Battery 100%, charged, on the 96 W adapter. Logs on this machine:
`pair-K1-stack.log`, `pair-K1-alone.log`; memory and tile quality from `src/fast/bench.py` (`k1-mem-*.log`).

| Pair | Side | Warm-up | Timed runs, s | Middle 3 min | Middle 3 max | Spread |
|---|---|---:|---|---:|---:|---:|
| K1 stack | before O1–O10 | 5.47 s | 5.301, 5.301, 5.304, 5.308, 5.308 | 5.301 | 5.308 | 0.1% |
| K1 stack | after O1–O10, K1 | 4.98 s | 4.674, 4.676, 4.676, 4.675, 4.678 | 4.675 | 4.676 | 0.0% |
| K1 alone | before base | 14.99 s | 14.833, 14.835, 14.861, 14.864, 14.889 | 14.835 | 14.864 | 0.2% |
| K1 alone | after K1 | 12.53 s | 12.485, 12.473, 12.530, 12.510, 12.522 | 12.485 | 12.522 | 0.3% |

GPU memory held by the driver, and quality against the baseline on the tile (forced sort order): K1 alone 9.7 GiB, 140.8 dB;
O1–O10 with K1 5.2 GiB, 65.1 dB.

Ceiling, a throwaway flag that skipped window attention entirely (wrong output; removed from the code afterwards): O1–O10
5.301–5.305 s, without window attention 3.827–3.829 s (paired).

### Tile, O3 to O10, paired

[`src/fast/bench_pair.py`](../../src/fast/bench_pair.py): two models in one process, timed runs alternating; 20 s idle between pairs.
Battery 100%, charged, on the 96 W adapter. Logs on this machine: `pair-*.log`. A pair with a side whose middle 3 spread more than 1%
was rerun once; the table shows the rerun (O3 stack, O4 alone, O5 alone, O6 alone, O8 alone, O9 alone), whose first runs are in the
`pair-*.log` without `-rerun`. Quality for the stacks: 65.1 dB against the baseline on the tile for every stack.

| Pair | Side | Warm-up | Timed runs, s | Middle 3 min | Middle 3 max | Spread |
|---|---|---:|---|---:|---:|---:|
| O3 alone | before base | 14.97 s | 14.813, 14.835, 14.841, 14.910, 14.911 | 14.835 | 14.910 | 0.5% |
| O3 alone | after O3 | 13.79 s | 13.830, 13.837, 13.874, 13.914, 13.985 | 13.837 | 13.914 | 0.6% |
| O3 stack | before O1-O2 | 9.65 s | 9.420, 9.320, 9.316, 9.314, 9.313 | 9.314 | 9.320 | 0.1% |
| O3 stack | after O1-O3 | 8.50 s | 8.329, 8.321, 8.309, 8.310, 8.307 | 8.309 | 8.321 | 0.1% |
| O4 alone | before base | 15.70 s | 15.079, 14.981, 14.965, 15.107, 15.159 | 14.981 | 15.107 | 0.8% |
| O4 alone | after O4 | 15.08 s | 14.860, 14.822, 14.848, 14.957, 15.212 | 14.848 | 14.957 | 0.7% |
| O4 stack | before O1-O3 | 8.57 s | 8.464, 8.387, 8.377, 8.366, 8.374 | 8.374 | 8.387 | 0.1% |
| O4 stack | after O1-O4 | 8.45 s | 8.347, 8.309, 8.340, 8.294, 8.319 | 8.309 | 8.340 | 0.4% |
| O5 alone | before base | 15.47 s | 15.044, 14.922, 14.994, 14.997, 15.114 | 14.994 | 15.044 | 0.3% |
| O5 alone | after O5 | 14.09 s | 13.877, 13.863, 13.875, 14.010, 14.121 | 13.875 | 14.010 | 1.0% |
| O5 stack | before O1-O4 | 8.67 s | 8.386, 8.287, 8.249, 8.261, 8.247 | 8.249 | 8.287 | 0.5% |
| O5 stack | after O1-O5 | 7.28 s | 7.213, 7.424, 7.150, 7.187, 7.160 | 7.160 | 7.213 | 0.7% |
| O6 alone | before base | 16.16 s | 15.081, 14.993, 15.003, 15.068, 15.173 | 15.003 | 15.081 | 0.5% |
| O6 alone | after O6 | 15.15 s | 15.076, 14.950, 15.021, 15.079, 15.300 | 15.021 | 15.079 | 0.4% |
| O6 stack | before O1-O5 | 7.32 s | 7.168, 7.158, 7.150, 7.144, 7.145 | 7.145 | 7.158 | 0.2% |
| O6 stack | after O1-O6 | 7.28 s | 7.160, 7.115, 7.121, 7.111, 7.113 | 7.113 | 7.121 | 0.1% |
| O7 alone | before base | 15.07 s | 14.857, 14.840, 14.841, 14.838, 15.028 | 14.840 | 14.857 | 0.1% |
| O7 alone | after O7 | 14.29 s | 14.277, 14.258, 14.259, 14.262, 14.539 | 14.259 | 14.277 | 0.1% |
| O7 stack | before O1-O6 | 7.31 s | 7.222, 7.193, 7.139, 7.131, 7.146 | 7.139 | 7.193 | 0.8% |
| O7 stack | after O1-O7 | 7.08 s | 6.983, 7.146, 6.923, 6.944, 6.995 | 6.944 | 6.995 | 0.7% |
| O8 alone | before base | 15.33 s | 14.920, 14.843, 14.898, 14.913, 15.013 | 14.898 | 14.920 | 0.2% |
| O8 alone | after O8 | 15.03 s | 14.978, 14.826, 14.850, 14.939, 15.048 | 14.850 | 14.978 | 0.9% |
| O8 stack | before O1-O7 | 7.09 s | 6.961, 6.982, 6.928, 6.919, 6.923 | 6.923 | 6.961 | 0.5% |
| O8 stack | after O1-O8 | 6.99 s | 6.928, 6.912, 6.916, 6.909, 6.908 | 6.909 | 6.916 | 0.1% |
| O9 alone | before base | 15.32 s | 14.937, 14.873, 14.874, 14.969, 15.016 | 14.874 | 14.969 | 0.6% |
| O9 alone | after O9 | 14.03 s | 13.957, 13.868, 13.886, 13.968, 14.029 | 13.886 | 13.968 | 0.6% |
| O9 stack | before O1-O8 | 7.02 s | 6.951, 6.919, 6.912, 6.913, 6.906 | 6.912 | 6.919 | 0.1% |
| O9 stack | after O1-O9 | 5.84 s | 5.770, 5.757, 5.755, 5.750, 5.749 | 5.750 | 5.757 | 0.1% |
| O10 alone | before base | 15.11 s | 14.842, 14.836, 14.837, 14.853, 15.236 | 14.837 | 14.853 | 0.1% |
| O10 alone | after O10 | 14.42 s | 14.407, 14.398, 14.399, 14.487, 15.466 | 14.399 | 14.487 | 0.6% |
| O10 stack | before O1-O9 | 5.85 s | 5.964, 5.775, 5.760, 5.761, 5.751 | 5.760 | 5.775 | 0.3% |
| O10 stack | after O1-O10 | 5.49 s | 5.331, 5.347, 5.347, 5.345, 5.337 | 5.337 | 5.347 | 0.2% |

### Tile, O3 to O10, separate processes: not used

The same configurations each timed in its own process, one after another (`oall-*.log`). The machine drifted: O1 + O2 measured
10.65–10.84 s here, against 9.47 s in the O2 section and 9.45–9.56 s in a recheck right after; O4 alone came out slower than the
baseline although it only removes a copy. Eight of the 18 runs were flagged above 1% spread. Replaced by the paired runs above.
GPU memory from this session is used in the O3 to O10 sections, since it does not depend on speed: alone 10.1 (O3), 10.0 (O4 to O8),
11.9 (O9), 11.7 GiB (O10); stacks O1–O3 5.3, O1–O4 5.7, O1–O5 5.7, O1–O6 to O1–O8 5.3, O1–O9 6.3, O1–O10 6.7 GiB.

## Peak rates

`probe_peak.py` (a first-round script, since retired):

| | PyTorch | MLX |
|---|---:|---:|
| fp16 matmul 2048³ | 6.87 TFLOPS | 6.81 TFLOPS |
| fp16 matmul 4096³ | 7.49 TFLOPS | 7.51 TFLOPS |
| fp16 matmul 8192³ | 7.41 TFLOPS | 7.60 TFLOPS |
| (200,704 × 630) @ (630 × 210) | 4.49 TFLOPS, 11.8 ms | |
| Copy 256 MB (read + write) | 213 GB/s | 215 GB/s |
| Sum 256 MB (read) | 202 GB/s | |
