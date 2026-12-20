# Home GPU Server Spec

## Summary

| Component | Spec |
|---|---|
| GPU | 1× NVIDIA GeForce RTX 2080 Ti, 11 GB (Turing, SM 7.5) |
| CPU | Intel Core i9-9900KF, 8 cores / 16 threads |
| RAM | 62 GiB usable, 2 GiB swap |
| Storage | 1 TB NVMe (internal), 1 TB USB SSD (external) |
| OS | Ubuntu 24.04.1 LTS, kernel 6.8.0-48 |

## GPU

| Property | Value |
|---|---|
| Chip | TU102 (1E04-300-A1) |
| Compute capability | 7.5 |
| Streaming multiprocessors | 68 |
| CUDA cores | 4352 (*nominal*, 64 per SM) |
| Memory | 11264 MiB total; 10820 MiB visible to CUDA |
| Memory bus | 352-bit |
| Memory bandwidth | 616 GB/s (*nominal*, 352-bit at 14 Gbps) |
| L2 cache | 5.5 MiB |
| Clock reported by CUDA | 1545 MHz |
| Maximum graphics clock | 2100 MHz (upper limit, not a sustained speed) |
| Power limit | 250 W (adjustable from 100 to 280 W) |
| Slowdown / shutdown temperature | 91 °C / 94 °C |
| PCIe | Gen 3 ×16 (drops to Gen 1 when idle) |
| ECC / MIG | Not available |

### Kernel limits

Reported by `cudaGetDeviceProperties`.

| Limit | Value |
|---|---|
| Shared memory per block, default | 48 KiB |
| Shared memory per block, opt-in maximum | 64 KiB |
| Shared memory per SM | 64 KiB |
| 32-bit registers per SM | 65,536 (256 KiB) |
| Threads per SM | 1024 |
| Threads per block | 1024 |
| Warp size | 32 |
| FP32:FP64 throughput ratio | 32:1 |
| Async copy engines | 3 |

A block that uses more than 32 KiB of shared memory has an SM to itself, since each SM has 64 KiB.

## CPU

| Property | Value |
|---|---|
| Clock | 3.6 GHz base, 5.0 GHz maximum |
| Cache | L1d 8 × 32 KiB, L2 8 × 256 KiB, L3 16 MiB shared |
| Vector extensions | AVX2, FMA, F16C (no AVX-512) |
| NUMA nodes | 1 |

## Storage

| Device | Connection | Size |
|---|---|---|
| NVMe SSD | PCIe Gen 3 ×4 | 1 TB |
| USB SSD | USB | 1 TB |

## Network

The server is on Wi-Fi (Intel Cannon Lake CNVi). Its Ethernet port (Intel I219-V) has no cable connected, so allow for slower transfers of large datasets.

## Software

| Component | Version |
|---|---|
| NVIDIA driver | 595.99.02 (supports up to CUDA 13.2) |
| CUDA toolkit | 12.9 (`/usr/local/cuda`) |
| Nsight Compute (`ncu`) | 2025.2.1 |
| Nsight Systems (`nsys`) | 2025.1.3 |
| GCC | 13.3.0 (default); 11 and 12 also installed |
| CMake | 3.28.3 |
| System Python | 3.12.3 |
| Docker | 29.9.2 |

- `nvcc` and `ncu` are in `/usr/local/cuda/bin`, which is not on `PATH` in non-interactive SSH sessions.
- Clang and Ninja are not on `PATH` either.

### This project

| Component | Version |
|---|---|
| Working copy | `~/fast-atd-sr` (`src`, `tests`, `samples` and `weights` copied from the main copy) |
| venv | `~/fast-atd-sr/.venv`, system Python 3.12.3 |
| PyTorch | 2.14.1+cu126 (CUDA 12.6 runtime; its arch list includes `sm_75`) |
| Other packages | numpy 2.2.6, pillow 12.3.0, safetensors 0.8.0, ninja |

- PyTorch 2.14.1 has no CUDA 12.9 build on its package index, so the venv uses the CUDA 12.6 one. The CUDA kernels compile
  with the 12.9 toolkit's `nvcc` against it without trouble.
- The CUDA kernels ([`src/fast/kernels_cuda.py`](../../src/fast/kernels_cuda.py)) are compiled by
  `torch.utils.cpp_extension.load_inline` on first use, in about 100 s, and cached in `~/.cache/torch_extensions`.
  `kernels_cuda.py` puts the venv's `bin` folder (for `ninja`) and `/usr/local/cuda/bin` (for `nvcc`) on `PATH` itself.
- Flash attention is not built for SM 7.5, so `scaled_dot_product_attention` uses its memory-efficient backend here.

## Refreshing this document

```bash
lscpu; free -h; lsblk -o NAME,MODEL,SIZE,TRAN,FSTYPE,MOUNTPOINT; df -hT
nvidia-smi -q
/usr/local/cuda/bin/nvcc --version
```

The kernel limits came from a short CUDA program that calls `cudaGetDeviceProperties`.
