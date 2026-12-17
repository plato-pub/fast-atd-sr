# fast-atd-sr
High-performance ATD image super-resolution with custom GPU kernels for CUDA (and Apple Silicon, maybe)


# Motivation
Adaptive Token Dictionary (ATD) is a high-quality transformer-based image restoration and super-resolution architecture (CVPR 2024, TPAMI 2026), particularly promising for restoring real photographs, including scanned historical and family photos.

Its reference PyTorch implementation performs token sorting, feature gathering, padding, attention and inverse permutation as separate operations, presenting opportunities for GPU kernel fusion and memory optimization.

# Objective
Accelerate ATD inference while preserving the original model's output quality, without retraining or modifying the model architecture.

# Approach
- Baseline: Establish reproducible performance benchmarks using the original PyTorch implementation and the 4xNomosWebPhoto_atd checkpoint.
- Custom kernels: Optimize Adaptive Category-based Multi-Head Self-Attention (AC-MSA) through indexed QKV loading, fused attention and direct output scattering.
- GPU backends: Support CUDA initially, including RTX 2080 Ti (SM 7.5), followed by Metal/MLX on Apple Silicon.
- Large images: Support memory-efficient tiled inference for high-resolution photographs.

# Success criteria
- Run A LOT faster on my 2090 Ti GPU without compromising quality
