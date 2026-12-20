# Measurements: home GPU server, NVIDIA RTX 2080 Ti

Every CUDA performance number in this project is measured here. What each number means for the project is in
[optimizations.md](../performance/optimizations.md).

## Machine

Full spec, including GPU limits and software: [gpu-server-spec.md](../hardware/gpu-server-spec.md).

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2080 Ti, 11 GB (Turing, SM 7.5), driver 595.99.02 |
| CPU | Intel Core i9-9900KF |
| OS | Ubuntu 24.04.1 LTS |
| Python | 3.12.3 |
| PyTorch | 2.14.1+cu126; CUDA kernels built with `nvcc` 12.9 |

**Conditions:** no other jobs on the GPU (it was idle at 31 °C before the run, with 20 MiB in use). The whole measurement ran
as one script, [`src/fast/run_path_cuda.sh`](../../src/fast/run_path_cuda.sh), with 20 s idle between runs. Its logs are in
`~/fast-atd-sr/logs` on this machine; they are not published, and every number from them is in this file. No pair had a side whose middle 3 spread more than 1%, so none was rerun.

## Workloads

| Name | What |
|---|---|
| Tile | 448×448 from `samples/knitter_input.png`: rows 200–647, columns 150–597. 200,704 pixels, 784 windows of 256 |

Quality columns are defined in [optimizations.md](../performance/optimizations.md): agreement with the official fp32 output,
sort order forced ([why](../learning/atd-reading-notes.md#5-numerical-behaviour)), with bars of 90 dB fp32 and 55 dB fp16.
GPU memory is the peak reserved by PyTorch's allocator (`torch.cuda.max_memory_reserved`).

## Whole model

### Tile, official code: the baseline

[`src/official/bench.py`](../../src/official/bench.py) `--device cuda`: the official ATD v1 code, official ×4 settings, fp32,
one warm-up run then 5 timed runs, each in a fresh process. Logs: `baseline-a.log`, `baseline-b.log`, `baseline-c.log`.

| Run | Warm-up | Timed runs, s | Middle 3 min | Middle 3 max | Spread |
|---|---:|---|---:|---:|---:|
| fp32, a | 6.55 s | 6.342, 6.343, 6.361, 6.356, 6.366 | 6.343 | 6.361 | 0.3% |
| fp32, b | 6.56 s | 6.356, 6.369, 6.376, 6.377, 6.395 | 6.369 | 6.377 | 0.1% |
| fp32, c (the one reported in [optimizations.md](../performance/optimizations.md#baseline)) | 6.57 s | 6.363, 6.375, 6.379, 6.382, 6.391 | 6.375 | 6.382 | 0.1% |

- Output 1,792 × 1,792, all values finite. Peak GPU memory reserved 6.3 GiB.

### Tile, O1 to O10 and the CUDA variants, paired

[`src/fast/bench_pair.py`](../../src/fast/bench_pair.py): two models in one process, timed runs alternating. "Alone" pairs the
official code (`base`) against the step alone; "stack" pairs the stack without the step against the stack with it. Logs:
`pair-*.log`.

| Pair | Side | Warm-up | Timed runs, s | Middle 3 min | Middle 3 max | Spread | Ratio of medians |
|---|---|---:|---|---:|---:|---:|---:|
| O1 | before base | 6.55 s | 6.370, 6.376, 6.387, 6.402, 6.395 | 6.376 | 6.395 | 0.3% |  |
| O1 | after O1 | 4.60 s | 4.196, 4.187, 4.224, 4.208, 4.208 | 4.196 | 4.208 | 0.3% | 0.659 |
| O2 alone | before base | 6.58 s | 6.391, 6.405, 6.408, 6.409, 6.413 | 6.405 | 6.409 | 0.1% |  |
| O2 alone | after O2 | 6.36 s | 6.390, 6.398, 6.389, 6.406, 6.392 | 6.390 | 6.398 | 0.1% | 0.998 |
| O2 stack | before O1-O1 | 4.87 s | 4.190, 4.182, 4.188, 4.203, 4.195 | 4.188 | 4.195 | 0.2% |  |
| O2 stack | after O1-O2 | 4.17 s | 4.176, 4.179, 4.206, 4.189, 4.206 | 4.179 | 4.206 | 0.6% | 1.000 |
| O3 alone | before base | 6.58 s | 6.383, 6.410, 6.396, 6.397, 6.406 | 6.396 | 6.406 | 0.2% |  |
| O3 alone | after O3 | 6.38 s | 6.386, 6.391, 6.387, 6.383, 6.400 | 6.386 | 6.391 | 0.1% | 0.998 |
| O3 stack | before O1-O2 | 4.88 s | 4.172, 4.177, 4.187, 4.198, 4.194 | 4.177 | 4.194 | 0.4% |  |
| O3 stack | after O1-O3 | 4.16 s | 4.176, 4.190, 4.181, 4.185, 4.194 | 4.181 | 4.190 | 0.2% | 1.000 |
| O4 alone | before base | 6.58 s | 6.385, 6.404, 6.398, 6.418, 6.415 | 6.398 | 6.415 | 0.3% |  |
| O4 alone | after O4 | 6.31 s | 6.324, 6.329, 6.319, 6.337, 6.325 | 6.324 | 6.329 | 0.1% | 0.988 |
| O4 stack | before O1-O3 | 4.85 s | 4.164, 4.172, 4.186, 4.190, 4.188 | 4.172 | 4.188 | 0.4% |  |
| O4 stack | after O1-O4 | 4.13 s | 4.144, 4.148, 4.145, 4.151, 4.152 | 4.145 | 4.151 | 0.1% | 0.991 |
| O5 alone | before base | 6.58 s | 6.383, 6.401, 6.412, 6.416, 6.405 | 6.401 | 6.412 | 0.2% |  |
| O5 alone | after O5 | 5.02 s | 5.025, 5.038, 5.049, 5.046, 5.043 | 5.038 | 5.046 | 0.2% | 0.787 |
| O5 stack | before O1-O4 | 4.83 s | 4.134, 4.136, 4.145, 4.149, 4.156 | 4.136 | 4.149 | 0.3% |  |
| O5 stack | after O1-O5 | 3.20 s | 3.206, 3.211, 3.213, 3.226, 3.226 | 3.211 | 3.226 | 0.5% | 0.775 |
| O6 alone | before base | 6.57 s | 6.381, 6.411, 6.406, 6.417, 6.408 | 6.406 | 6.411 | 0.1% |  |
| O6 alone | after O6 | 6.30 s | 6.261, 6.278, 6.281, 6.283, 6.281 | 6.278 | 6.281 | 0.1% | 0.980 |
| O6 stack | before O1-O5 | 3.89 s | 3.203, 3.212, 3.214, 3.225, 3.222 | 3.212 | 3.222 | 0.3% |  |
| O6 stack | after O1-O6 | 3.13 s | 3.085, 3.091, 3.098, 3.102, 3.106 | 3.091 | 3.102 | 0.3% | 0.964 |
| O7 alone | before base | 6.58 s | 6.394, 6.412, 6.404, 6.408, 6.411 | 6.404 | 6.411 | 0.1% |  |
| O7 alone | after O7 | 5.05 s | 5.080, 5.088, 5.078, 5.083, 5.081 | 5.080 | 5.083 | 0.1% | 0.793 |
| O7 stack | before O1-O6 | 3.83 s | 3.080, 3.090, 3.093, 3.095, 3.104 | 3.090 | 3.095 | 0.2% |  |
| O7 stack | after O1-O7 | 2.23 s | 2.228, 2.236, 2.240, 2.246, 2.251 | 2.236 | 2.246 | 0.4% | 0.724 |
| O8 alone | before base | 6.59 s | 6.388, 6.413, 6.409, 6.423, 6.414 | 6.409 | 6.414 | 0.1% |  |
| O8 alone | after O8 | 6.31 s | 6.330, 6.349, 6.357, 6.352, 6.369 | 6.349 | 6.357 | 0.1% | 0.990 |
| O8 stack | before O1-O7 | 2.99 s | 2.227, 2.229, 2.238, 2.243, 2.245 | 2.229 | 2.243 | 0.6% |  |
| O8 stack | after O1-O8 | 2.23 s | 2.235, 2.243, 2.245, 2.251, 2.254 | 2.243 | 2.251 | 0.3% | 1.003 |
| O9 alone | before base | 6.58 s | 6.390, 6.417, 6.414, 6.417, 6.418 | 6.414 | 6.417 | 0.0% |  |
| O9 alone | after O9 | 6.33 s | 6.340, 6.348, 6.363, 6.366, 6.369 | 6.348 | 6.366 | 0.3% | 0.992 |
| O9 stack | before O1-O8 | 2.99 s | 2.231, 2.237, 2.244, 2.245, 2.253 | 2.237 | 2.245 | 0.4% |  |
| O9 stack | after O1-O9 | 2.12 s | 2.114, 2.123, 2.125, 2.131, 2.131 | 2.123 | 2.131 | 0.4% | 0.947 |
| O10 alone | before base | 6.58 s | 6.404, 6.398, 6.423, 6.423, 6.415 | 6.404 | 6.423 | 0.3% |  |
| O10 alone | after O10 | 6.30 s | 6.300, 6.307, 6.318, 6.338, 6.322 | 6.307 | 6.322 | 0.2% | 0.985 |
| O10 stack | before O1-O9 | 2.88 s | 2.112, 2.117, 2.124, 2.126, 2.129 | 2.117 | 2.126 | 0.4% |  |
| O10 stack | after O1-O10 | 1.95 s | 1.946, 1.955, 1.956, 1.959, 1.964 | 1.955 | 1.959 | 0.2% | 0.921 |
| O9-C alone | before base | 6.57 s | 6.382, 6.401, 6.404, 6.409, 6.424 | 6.401 | 6.409 | 0.1% |  |
| O9-C alone | after O9-C | 6.20 s | 6.207, 6.216, 6.216, 6.236, 6.221 | 6.216 | 6.221 | 0.1% | 0.971 |
| O9-C stack | before O1-O10 | 2.70 s | 1.946, 1.951, 1.957, 1.959, 1.960 | 1.951 | 1.959 | 0.4% |  |
| O9-C stack | after O1-O10,O9-C | 1.91 s | 1.905, 1.912, 1.913, 1.915, 1.918 | 1.912 | 1.915 | 0.1% | 0.978 |
| O10-C alone | before base | 6.57 s | 6.403, 6.411, 6.422, 6.423, 6.429 | 6.411 | 6.423 | 0.2% |  |
| O10-C alone | after O10-C | 6.16 s | 6.188, 6.179, 6.206, 6.204, 6.210 | 6.188 | 6.206 | 0.3% | 0.966 |
| O10-C stack | before O1-O10,O9-C | 2.67 s | 1.902, 1.907, 1.911, 1.915, 1.916 | 1.907 | 1.915 | 0.4% |  |
| O10-C stack | after O1-O10,O9-C,O10-C | 1.86 s | 1.858, 1.866, 1.869, 1.872, 1.872 | 1.866 | 1.872 | 0.3% | 0.978 |
| K1-C alone | before base | 6.57 s | 6.388, 6.388, 6.396, 6.412, 6.419 | 6.388 | 6.412 | 0.4% |  |
| K1-C alone | after K1-C | 5.69 s | 5.663, 5.673, 5.684, 5.686, 5.700 | 5.673 | 5.686 | 0.2% | 0.889 |
| K1-C stack | before O1-O10,O9-C,O10-C | 2.62 s | 1.856, 1.860, 1.867, 1.868, 1.872 | 1.860 | 1.868 | 0.4% |  |
| K1-C stack | after O1-O10,O9-C,O10-C,K1-C | 1.76 s | 1.707, 1.713, 1.717, 1.719, 1.720 | 1.713 | 1.719 | 0.4% | 0.920 |
| K2-C alone | before base | 6.57 s | 6.380, 6.389, 6.398, 6.401, 6.405 | 6.389 | 6.401 | 0.2% |  |
| K2-C alone | after K2-C | 5.82 s | 5.778, 5.798, 5.807, 5.801, 5.821 | 5.798 | 5.807 | 0.1% | 0.907 |
| K2-C stack | before O1-O10,O9-C,O10-C,K1-C | 2.53 s | 1.708, 1.707, 1.715, 1.716, 1.718 | 1.708 | 1.716 | 0.5% |  |
| K2-C stack | after O1-O10,O9-C,O10-C,K1-C,K2-C | 1.70 s | 1.701, 1.705, 1.710, 1.714, 1.715 | 1.705 | 1.714 | 0.5% | 0.997 |
| K3-C alone | before base | 6.57 s | 6.393, 6.388, 6.398, 6.413, 6.417 | 6.393 | 6.413 | 0.3% |  |
| K3-C alone | after K3-C | 6.37 s | 6.342, 6.349, 6.368, 6.380, 6.378 | 6.349 | 6.378 | 0.5% | 0.995 |
| K3-C stack | before O1-O10,O9-C,O10-C,K1-C,K2-C | 2.53 s | 1.699, 1.702, 1.708, 1.713, 1.714 | 1.702 | 1.713 | 0.6% |  |
| K3-C stack | after O1-O10,O9-C,O10-C,K1-C,K2-C,K3-C | 1.69 s | 1.684, 1.690, 1.697, 1.698, 1.699 | 1.690 | 1.698 | 0.5% | 0.993 |
| K4-C alone | before base | 6.56 s | 6.379, 6.387, 6.407, 6.402, 6.403 | 6.387 | 6.403 | 0.3% |  |
| K4-C alone | after K4-C | 4.83 s | 4.824, 4.826, 4.854, 4.853, 4.836 | 4.826 | 4.853 | 0.5% | 0.755 |
| K4-C stack | before O1-O10,O9-C,O10-C,K1-C,K2-C,K3-C | 2.52 s | 1.682, 1.688, 1.693, 1.697, 1.699 | 1.688 | 1.697 | 0.5% |  |
| K4-C stack | after O1-O10,O9-C,O10-C,K1-C,K2-C,K3-C,K4-C | 1.61 s | 1.608, 1.613, 1.619, 1.622, 1.623 | 1.613 | 1.622 | 0.5% | 0.956 |

### Quality and memory of each configuration

[`src/fast/bench.py`](../../src/fast/bench.py) `--runs 1` (tile against the official fp32 output, sort order forced; peak GPU
memory) and [`src/fast/check.py`](../../src/fast/check.py) (the parrot: against the official fp32 output, sort order forced, and
against the original photo with the sort running freely). Logs: `quality-*.log`, `check-*.log`. Every output was finite.

| Configuration | Tile vs official | Parrot vs official | Parrot vs original (official 28.58 dB) | Peak GPU memory |
|---|---:|---:|---:|---:|
| fast model, no flags | identical | identical | 28.58 dB | 6.3 GiB |
| O1 | 64.9 dB | 68.5 dB | 28.57 dB | 3.2 GiB |
| O1-O2 | 64.9 dB | 68.5 dB | 28.57 dB | 3.2 GiB |
| O1-O3 | 64.9 dB | 68.5 dB | 28.57 dB | 3.2 GiB |
| O1-O4 | 64.9 dB | 68.5 dB | 28.57 dB | 3.0 GiB |
| O1-O5 | 64.9 dB | 68.5 dB | 28.57 dB | 3.0 GiB |
| O1-O6 | 64.9 dB | 68.5 dB | 28.57 dB | 3.2 GiB |
| O1-O7 | 64.9 dB | 68.5 dB | 28.57 dB | 3.2 GiB |
| O1-O8 | 64.9 dB | 68.5 dB | 28.57 dB | 3.2 GiB |
| O1-O9 | 64.9 dB | 68.5 dB | 28.59 dB | 3.8 GiB |
| O1-O10 | 64.9 dB | 68.5 dB | 28.58 dB | 4.1 GiB |
| O1-O10,O9-C | 64.9 dB | 68.5 dB | 28.58 dB | 4.3 GiB |
| O9-C alone | 141.5 dB | 144.3 dB | 28.58 dB | 7.5 GiB |
| O1-O10,O9-C,O10-C | 64.9 dB | 68.5 dB | 28.58 dB | 3.7 GiB |
| O10-C alone | 141.6 dB | 144.5 dB | 28.58 dB | 7.3 GiB |
| O1-O10,O9-C,O10-C,K1-C | 64.9 dB | 68.5 dB | 28.58 dB | 3.5 GiB |
| K1-C alone | 141.4 dB | 144.1 dB | 28.58 dB | 6.3 GiB |
| O1-O10,O9-C,O10-C,K1-C,K2-C | 64.9 dB | 68.5 dB | 28.60 dB | 3.3 GiB |
| K2-C alone | 141.4 dB | 144.2 dB | 28.58 dB | 6.2 GiB |
| O1-O10,O9-C,O10-C,K1-C,K2-C,K3-C | 64.9 dB | 68.4 dB | 28.60 dB | 3.2 GiB |
| K3-C alone | 141.2 dB | 144.3 dB | 28.58 dB | 6.2 GiB |
| O1-O10,O9-C,O10-C,K1-C,K2-C,K3-C,K4-C | 64.9 dB | 68.5 dB | 28.57 dB | 3.1 GiB |
| K4-C alone | 141.7 dB | 144.4 dB | 28.58 dB | 6.3 GiB |

## Steps alone

[`src/fast/bench_steps_cuda.py`](../../src/fast/bench_steps_cuda.py): each attention and FFN step on one real layer's inputs (block 1
of the O1-O10 model on the tile, fp16; layer 2, which is shifted, for window attention, layer 1 for the rest). 5 warm-up calls,
then 30 rounds with the variants alternating; medians, and the range of the middle half. Log: `steps.log`.

| Step | Median | Middle half |
|---|---:|---:|
| window: O9 (heads padded to 64) | 19.89 ms | 19.87–19.96 ms |
| window: O9-C (heads padded to 40) | 18.63 ms | 18.59–18.66 ms |
| window: K1-C | 9.98 ms | 9.95–10.02 ms |
| category: O10 (64) | 9.76 ms | 9.73–9.77 ms |
| category: O10-C (40) | 8.47 ms | 8.47–8.48 ms |
| category: K2-C | 8.41 ms | 8.38–8.44 ms |
| dictionary: O path + argmax | 1.58 ms | 1.58–1.59 ms |
| dictionary: K3-C | 1.14 ms | 1.14–1.15 ms |
| FFN: O7 (whole) | 6.59 ms | 6.58–6.61 ms |
| FFN: K4-C (whole) | 4.38 ms | 4.37–4.39 ms |
| FFN middle: O7 | 3.90 ms | 3.89–3.91 ms |
| FFN middle: K4-C kernel | 1.69 ms | 1.68–1.70 ms |

Largest output differences from O9 in window attention, after the output projection: O9-C 0 (identical),
K1-C 9.8e-04 (output peak 1.01), fp16 rounding.

An earlier probe of `scaled_dot_product_attention` alone, on the window shape (784 windows × 256 pixels × 6 heads, fp16), led
to O9-C and O10-C:

| Heads | No mask | With mask |
|---|---:|---:|
| Padded to 64 (O9) | 6.25 ms | 7.52 ms |
| Padded to 40 (O9-C) | 5.24 ms | 6.50 ms |
| Not padded (35) | 29.95 ms | 35.66 ms |
| Attention written out (O8) | 10.31 ms | 11.95 ms |

Flash attention reports "No available kernel" on SM 7.5; the padded calls run the memory-efficient kernel.

