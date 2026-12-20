# M4 Pro MacBook Pro Spec

The machine every Metal performance number in this project is measured on (the CUDA numbers come from the
[RTX 2080 Ti server](gpu-server-spec.md)). Its measurements are in
[apple-m4-pro-macbook-pro.md](../measurements/apple-m4-pro-macbook-pro.md).

## Summary

| Component | Spec |
|---|---|
| Model | MacBook Pro, Mac16,7 |
| Chip | Apple M4 Pro |
| GPU | 20 cores, Metal 3, Apple GPU family `applegpu_g16s` |
| CPU | 14 cores: 10 performance, 4 efficiency |
| Memory | 48 GB unified, shared by CPU and GPU |
| Storage | 460 GiB internal SSD, 230 GiB free |
| OS | macOS 15.7.4 (24G517), kernel 24.6.0 |
| Power | 96 W USB-C charger (see [Power](#power)) |

## GPU

| Property | Value |
|---|---|
| Cores | 20 |
| Metal | Metal 3 |
| Memory | the 48 GB unified pool; there is no separate VRAM |
| Recommended working set, from Metal | 36 GiB (38,654,705,664 bytes) |
| Largest single buffer, from Metal | 27 GiB (28,991,029,248 bytes) |
| Memory bandwidth | 273 GB/s (*nominal*); 213 GB/s copy, 202 GB/s read (*measured*) |
| fp16 matrix multiply | 7.5 TFLOPS (*measured*, 4096³ and 8192³) |

The working-set and buffer sizes come from MLX's `mx.metal.device_info()`. The measured rates come from a first-round probe script (`probe_peak.py`, since retired)
([results](../measurements/apple-m4-pro-macbook-pro.md#peak-rates)). Apple does not publish a peak fp16 rate for this GPU.

### Kernel limits

These are Apple's documented limits for this GPU family (*nominal*). They were not read from the device, because the machine has no
developer tools to build a query program.

| Limit | Value |
|---|---|
| Threadgroup memory per threadgroup | 32 KiB |
| Threads per threadgroup | 1024 |
| SIMD-group width | 32 |
| Matrix unit | 8×8 SIMD-group matrices (`simdgroup_matrix`) in fp16, bf16 and fp32 |

Threadgroup memory plays the role of CUDA's shared memory, and a SIMD group that of a warp
([matmul tutorial](../learning/gpu-matrix-multiplication-tutorial.md)).

## CPU

| Property | Performance cores | Efficiency cores |
|---|---|---|
| Count | 10 | 4 |
| L1 data cache per core | 128 KiB | 64 KiB |
| L2 cache, shared per cluster | 16 MiB | 4 MiB |

Cache line 128 bytes; page size 16 KiB. Instruction set extensions include fp16, bf16, int8 matrix multiply (I8MM), SME and SME2.

## Power

- Charger: Apple 96 W USB-C Power Adapter, negotiating 94 W (20 V, 4.7 A). Before that a 30 W charger, which
  could not keep up: GPU inference draws about 37–61 W, so long runs drained
  the battery even on mains power, and the battery was down to 7%.
- The lid is closed and sleep on mains power is disabled (`pmset -c disablesleep 1`).

Check the charger with `pmset -g ac` before benchmarking.

## Network

Wi-Fi only. With the lid closed it drops off the network for 2–5 minutes at a time while awake, so use long SSH timeouts and retry.

## Software

| Component | Version |
|---|---|
| Python, in the project's `.venv` | 3.12.14 |
| PyTorch (the project's `.venv`) | 2.14.1, MPS available |
| MLX (first-round environment, since retired) | 0.32.5 |
| Poetry | 2.5.3 (`~/.local/bin/poetry`) |

- Xcode and the Command Line Tools are **not installed**: there is no `xcrun`, Metal compiler or `git`, and `/usr/bin/python3` is
  a stub that asks to install them. Metal kernels are still compiled at run time, by PyTorch's `torch.mps.compile_shader`
  ([tutorial](../learning/metal_kernel_tutorial.md)).
- The repo's `src/`, `tests/`, `samples/` and Poetry files are copied to `~/fast-atd-sr` for benchmarking.

## Refreshing this document

```bash
system_profiler SPHardwareDataType SPDisplaysDataType SPPowerDataType
sw_vers; uname -r
sysctl hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize \
       hw.perflevel1.l1dcachesize hw.perflevel1.l2cachesize hw.cachelinesize hw.pagesize hw.optional.arm
df -h /; pmset -g batt; pmset -g ac
~/fast-atd-sr/.venv/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```
