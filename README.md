# fast-atd-sr

Adaptive Token Dictionary (ATD) is a high-quality transformer-based image restoration and super-resolution architecture (CVPR 2024, TPAMI 2026), particularly promising for restoring real photographs, including scanned historical and family photos.

On an Apple M4 Pro MacBook Pro, this project's optimised ATD enlarges a 448 × 448 image four times (to 1792 × 1792) in **4.05 s instead of 14.84 s, 3.66× faster than the official code**, with the same weights and the same image (65 dB PSNR against the official output: on average a seventh of one 8-bit brightness step). On an NVIDIA RTX 2080 Ti it takes **1.61 s instead of 6.38 s, 3.95× faster**.

The goals for this project:
* Learn how transformer-based super-resolution works, and how ATD adds to it.
* Accelerate inference while preserving the original model's output quality, without retraining or modifying the model architecture.
* Have fun exploring what makes the GPU tick, including writing custom kernels fusing operations around the standard attention mechanism.


# Major learning from this project

The abstraction layers between models and silicon were built to ration scarce expert effort. With AI, that effort is no longer scarce, and the layers start to show their cost. Generic interfaces force waste on any model that does not fit them, and portable layers lag or skip the hardware you actually have. Here, wherever a layer stood between an idea and the silicon, going around it took a session. And it paid: in this small project, fused kernels tailored to one model added another 1.16–1.32× on top of the best the standard stack could do, for days of work. Tailoring kernels to the application, rather than reusing standard ones, is now a high-return investment.

The standard stack's best answer was a stepping stone, not a ceiling: its fused attention gave a solid gain on both GPUs, and our own kernels then beat it.


# Hardware

The project targets consumer-grade hardware lying around at the home of an engineer, e.g., Apple Silicon-based laptops and, for some, an NVIDIA GPU card on a Linux server.
Metal on Apple Silicon comes first, then CUDA.

The Metal numbers below are from an [M4 Pro MacBook Pro](docs/hardware/apple-m4-pro-macbook-pro-spec.md) (20-core GPU, 48 GB, on its 96 W charger), the CUDA numbers from an [RTX 2080 Ti on a Linux server](docs/hardware/gpu-server-spec.md) (Turing, 11 GB).

# Results

| M4 Pro MacBook Pro (Metal) | Official code (fp32) | Optimised (fp16, O1–O10, K1–K4) |
|---|---:|---:|
| Time, 448 × 448 tile enlarged ×4 | 14.84 s | **4.05 s (3.66×)** |
| GPU memory | 10.0 GiB | 4.2 GiB |
| Against the official output | identical | 65.1 dB |
| Against the original photo (parrot) | 28.58 dB | 28.57 dB |

| RTX 2080 Ti (CUDA) | Official code (fp32) | Optimised (fp16, O1–O10, O9-C, O10-C, K1-C–K4-C) |
|---|---:|---:|
| Time, 448 × 448 tile enlarged ×4 | 6.38 s | **1.61 s (3.95×)** |
| GPU memory (peak reserved) | 6.3 GiB | 3.1 GiB |
| Against the official output | identical | 64.9 dB |
| Against the original photo (parrot) | 28.58 dB | 28.57 dB |

The stack's time after each step that counted:

![Stack time after each milestone](docs/performance/charts/stack-time.svg)

Every step tried, including the detours that did not help (dashed), each with a line on what it does and why:

![Path to the best time](docs/performance/charts/optimization-path.svg)

The same on the RTX 2080 Ti, where different steps count:

![Stack time after each milestone on the RTX 2080 Ti](docs/performance/charts/stack-time-cuda.svg)

![Path to the best time on the RTX 2080 Ti](docs/performance/charts/optimization-path-cuda.svg)

The knitter's face, enlarged four times: on the left by plain bicubic resizing of the input, on the right by the optimised model.

![Knitter's face, bicubic against ATD ×4](docs/images/knitter-face-before-after.jpg)

# What worked

Steps are labelled O (changes in PyTorch) and K (new Metal or CUDA kernels); speedups are on top of the steps before. [optimizations.md](docs/performance/optimizations.md) describes each one.

- **The biggest wins:**
  - **fp16** (O1, 1.20×), keeping fp32 only where the model overflows.
  - **Replacing the official expanded `torch.gather` and its inverse** with `index_select` and `index_copy_` (O2 and O3, 1.31× and 1.12×).
  - **Contiguous tokens after each block** (O5, 1.15×).
  - **PyTorch's fused attention for the window attention** (O9, 1.20×).
- **Smaller wins:** the FFN without transposes (O7, 1.02×) and PyTorch's fused attention for the category attention (O10, 1.08×).
- **Our own Metal kernels** fuse what PyTorch runs as separate passes, taking the stack from 5.34 s to 4.05 s:
  - **K1:** all of window attention, with the shift and mask done by addressing (1.13×).
  - **K2:** category attention read and written through the sort order (1.06×).
  - **K3:** dictionary-attention scores, softmax and argmax (1.06×).
  - **K4:** the FFN's GELU, depthwise convolution, GELU and residual add (1.03×).
- **On CUDA** the same O steps run unchanged, and Metal-specific steps have CUDA variants named `-C`:
  - **After fp16 (O1, 1.52×), the layout fixes count most:** the FFN without transposes (O7, 1.38×) and contiguous tokens (O5, 1.29×).
  - **The shift mask built once** (O6, 1.04×), which made no difference on the Apple GPU.
  - **The fused attention:** O9 and O10 (1.06× and 1.09×), then their variants with heads padded to 40 instead of 64 (O9-C and O10-C, 1.02× each).
  - **The CUDA kernels:** K1-C (1.09×) and K4-C (1.05×). K2-C and K3-C gain under 1.5% but stay in the stack (red on the chart).

# Surprises

- **A gather, not the attention, was the bottleneck.** Category and window attention do the same arithmetic, yet in an early profile category attention ran 2.6× slower. The cause was the official expanded `torch.gather`, not the sort or the attention itself.
- **Three "obvious" savings made no measurable difference on the Apple GPU:** skipping an empty padding copy (O4), building the shift mask once (O6), and adding the bias in place (O8). On CUDA, building the mask once does count (1.04×).
- **Matrix instructions did not beat the plain kernel.** K1 does one multiply-add at a time per thread, and none of seven versions built on Apple's 8 × 8 matrix instructions beat it measurably (the best, K1.M7, ties it). K1 appears limited by registers, not arithmetic: giving each thread more queries made it 2–17× slower, and trimming registers saved only 2%. Loading and computing are not overlapped within a threadgroup.
- **What is slow differs by GPU.** The gather fixes worth 1.31× and 1.12× on the Apple GPU change nothing on CUDA, while the FFN-layout fix worth 1.02× there is worth 1.38× on CUDA.
- **Rounding can flip a pixel's category.** Near-ties in the dictionary similarity fall the other way at about 0.1% of pixels when the scores are rounded differently (fp16 against fp32, or a fused kernel against PyTorch). That is why quality is compared with the sort order forced.

# Details

- [optimizations.md](docs/performance/optimizations.md): every step, with its timing, quality and reasoning.
- [k1-window-attention.md](docs/performance/k1-window-attention.md): the investigation around K1.
- Raw measurements: [M4 Pro MacBook Pro](docs/measurements/apple-m4-pro-macbook-pro.md), [RTX 2080 Ti](docs/measurements/nvidia-rtx-2080-ti.md).
- [history.md](docs/history.md): how the requirements and decisions evolved.

# Installation and usage

You need [Poetry](https://python-poetry.org/) and either an Apple Silicon Mac or a Linux machine with an NVIDIA GPU. With an NVIDIA GPU you also need the CUDA toolkit (`nvcc`, in `/usr/local/cuda`), with the same major version as the CUDA your PyTorch was built for: the CUDA kernels compile on the first run, in about 100 s, and are then cached. The tested setup is PyTorch 2.14.1+cu126 with the CUDA 12.9 toolkit ([details](docs/hardware/gpu-server-spec.md#this-project)). `poetry.lock` pins PyTorch's default Linux build, which uses CUDA 13 and so needs a CUDA 13 toolkit. Elsewhere the model runs without the kernels: O1–O10 on another GPU, O2–O10 in fp32 on the CPU.

1. Download `4xNomosWebPhoto_atd.safetensors` from [Hugging Face](https://huggingface.co/Phips/4xNomosWebPhoto_atd) into `weights/`.
2. Enlarge an image:
   ```bash
   ./upscale.sh samples/k23_clean_input.png                 # 4 times the input size, saved as out/k23_clean_x4.png
   ./upscale.sh --scale 2 -o out samples/knitter_input.png  # 2 times the input size, saved as out/knitter_x2.png
   ./upscale.sh --opt '' --fp32 photo.png                   # the official model, for comparison
   ```
   The model always enlarges four times; `--scale 2` or `--scale 3` resizes that result down (Lanczos) to two or three times the input size. The first run creates the Python environment (`.venv`). Large images are processed in tiles.
3. Run the tests: `.venv/bin/python -m unittest discover -s tests -v`.

To learn how it works:
- [How transformer super-resolution works](docs/learning/transformer-sr-tutorial.md).
- [ATD reading notes](docs/learning/atd-reading-notes.md) and [ATD's data flow, in pictures](docs/learning/atd-visual-dataflow.md).
- [GPU matrix multiplication](docs/learning/gpu-matrix-multiplication-tutorial.md) and [attention kernels](docs/learning/gpu-attention-kernel-tutorial.md).
- [Writing a custom Metal kernel on Apple Silicon](docs/learning/metal_kernel_tutorial.md).

# Development tools

This project is developed with [Claude Code](https://claude.com/claude-code), Anthropic's coding agent, using the Claude Opus 5.5 model (`claude-opus-5-5`).

# License

BSD 3-Clause (see [LICENSE](LICENSE)). The ATD model code in `src/official`, its modified copy in `src/fast/atd_arch.py` and the teaching rewrite in `docs/learning/code/atd.py` come from the official ATD repository and stay under the Apache License 2.0; see [NOTICE](NOTICE).
