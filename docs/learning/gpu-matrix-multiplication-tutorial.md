# GPU Kernel Programming Through Matrix Multiplication

## Overview

### 1. One thread computes one number

![Matrix multiplication: select a row of A and a column of B to compute 19](charts/01-matrix-multiplication.png)

Four numbers to compute. In a naive GPU implementation, assign one thread to each output number. All four can work in parallel.

### 2. Organize threads into groups

Now imagine a 16 × 16 result matrix, containing 256 numbers. Divide it into four 8 × 8 output tiles.

![Divide the result matrix into threadgroups; zoom into a 64-thread group with two SIMD-groups](charts/02-threadgroups.png)

- **Grid:** the entire job.
- **Threadgroup:** a team responsible for one block of the result.
- **SIMD-group:** 32 threads within that team executing instructions together.
- **Thread:** an individual worker.

This is a simple illustrative assignment. In optimized kernels, a thread can own multiple result elements.

### 3. Why group threads together?

Because they need many of the same input numbers.

![Two result tiles require the same band of A, but different bands of B](charts/03-input-reuse.png)

Instead of every thread fetching its own inputs, the team loads the relevant portions of A and B into shared memory once and reuses them.

### 4. The memory hierarchy

![Device memory, team-shared memory, SIMD-groups and private registers](charts/04-memory-hierarchy.png)

Think of it as a warehouse, a shared workbench, and each worker's hands.

### 5. The next optimization: matrix hardware

Instead of individual threads calculating individual numbers, Apple GPU matrix instructions allow 32 threads to **cooperatively multiply entire 8 × 8 matrix tiles**.

![Cooperative hardware matrix multiply-accumulate](charts/05-matrix-hardware.png)

This is the progression: scalar multiplication → parallel threads → threadgroups → shared memory → cooperative matrix multiplication → tiling larger matrices.

---

## FAQ

### 1. Is work distributed by who produces the results, but different groups still need to share data?

Exactly. That's the fundamental intuition behind matrix multiplication on a GPU.

- **Work distribution follows output ownership:** each threadgroup produces a distinct portion of the result.
- **Input dependencies overlap:** different threadgroups may need the same portions of the input matrices.

![Different output regions share an input band](charts/03-input-reuse.png)

There is one important distinction in what we mean by sharing:

- **Within a threadgroup:** threads cooperatively load data into shared memory and reuse it.
- **Across threadgroups:** groups can read the same device-memory data, but they cannot directly access each other's threadgroup memory. Each group generally loads its own copy, potentially benefiting from GPU caches.

Choosing how to partition the output determines how much input data can be reused versus how much must be loaded repeatedly.

### 2. When you say grouping threads, do you mean the SIMD-group? Can each thread only multiply-add a scalar at a time?

Not quite. There are two different ways of grouping threads.

- **Threadgroup:** groups threads so they can share memory and synchronize.
- **SIMD-group:** groups threads so they execute instructions together.

For ordinary scalar arithmetic:

```cpp
c += a * b;
```

Each of the 32 lanes executes this instruction on its own operands.

Apple GPUs also support collective matrix operations:

```cpp
simdgroup_multiply_accumulate(C, A, B, C);
```

![A group of 32 lanes cooperates on an 8 × 8 matrix operation](charts/05-matrix-hardware.png)

This 8 × 8 matrix multiply-accumulate represents 512 scalar multiply-adds mathematically. One lane is not necessarily limited to a single arithmetic operation per physical clock cycle; throughput depends on the hardware and instruction type.

### 3. So a threadgroup shares memory (same latency?), and a SIMD-group shares instructions?

Yes. That's the right mental model.

| | Threadgroup | SIMD-group |
|---|---|---|
| What is shared? | Memory | Instruction execution |
| Example size | 128 threads | 32 threads |
| Exchange data | Shared memory | SIMD shuffle instructions |
| Synchronization | Threadgroup barrier | Executes together; use synchronization as required |

Two qualifications:

- **Same memory latency?** All SIMD-groups in a threadgroup can access the same allocation. Actual latency and throughput can vary with access patterns and contention.
- **Same instructions?** Yes, but each lane has its own data and registers. Diverging conditional branches can reduce parallel efficiency.

**Threadgroup = memory cooperation. SIMD-group = execution cooperation. Thread = individual data and registers.**

### 4. How much memory is shared?

On the Apple M4 Pro, Metal allows up to **32 KiB of threadgroup memory per threadgroup**, regardless of how many SIMD-groups it contains.

![32 KiB shared across a 128-thread group](charts/06-shared-memory-capacity.png)

| Type | Elements in 32 KiB |
|---|---:|
| FP32 | 8,192 |
| FP16 | 16,384 |
| INT8 | 32,768 |

This is why tiling is fundamental: load a small portion of the input matrices, reuse it, then load the next portion. Using less shared memory may also allow more groups to execute concurrently. The 32 KiB limit is per allocation, not necessarily the total physical on-chip memory of a GPU core.

### 5. A threadgroup produces a submatrix and needs a band of rows and a band of columns. What if even one row plus one column exceeds shared memory?

**Slice the inputs along the inner dimension.** A threadgroup owns a complete output submatrix but does not need to load the entire input bands at once.

![Corresponding slices of the two input bands contribute to the same output tile](charts/07-inner-dimension-tiling.png)

The group walks through the bands, multiplying corresponding slices and accumulating partial results.

Even a dot product works this way:

```text
1×5 + 2×6 + 3×7 + 4×8
= (1×5 + 2×6) + (3×7 + 4×8)
= 17 + 53 = 70
```

**Concrete example:** FP16 matrices A (1024 × 16384) and B (16384 × 1024). One full row of A plus one full column of B requires 64 KiB, exceeding the 32 KiB limit.

Instead, assign each group a 32 × 32 output tile and process 64 elements of the inner dimension at a time.

| Input | Tile shape | Shared memory |
|---|---|---:|
| A | 32 × 64 | 4 KiB |
| B | 64 × 32 | 4 KiB |
| Total | | 8 KiB |

```python
C_tile = zeros(32, 32)

for k in range(0, 16384, 64):
    load_A_tile_into_shared_memory()
    load_B_tile_into_shared_memory()
    synchronize_threads()

    C_tile += A_tile @ B_tile

    synchronize_threads()

store(C_tile)
```

Repeat **256 times** while reusing the same 8 KiB shared workspace. The running output accumulators can remain in the threads' registers.

**Partition the output spatially across threadgroups; partition the inner dimension over time.**

### 6. What does "load" mean?

Copy data from device memory into the threadgroup's shared memory.

![GPU threads cooperatively copy the highlighted input tile](charts/08-cooperative-load.png)

Who performs the copy? The GPU threads themselves, cooperatively.

```cpp
// A, offset and thread_id are supplied.
threadgroup float tile[1024];

for (uint i = thread_id; i < 1024; i += 128) {
    tile[i] = A[offset + i];
}

threadgroup_barrier(mem_flags::mem_threadgroup);
```

With 128 threads copying 1,024 contiguous numbers, each copies eight numbers. The barrier ensures everyone finishes copying before anyone starts consuming the shared data.

There is no separate CPU involvement. This is part of the kernel itself.

### 7. Is that pipelined?

Not in the simple example, but optimized GPU kernels can pipeline it.

![Sequential vs. overlapped loading and computation](charts/09-pipeline-timing.png)

**Double buffering:** allocate two buffers in shared memory. One holds the current tile while the next tile is loaded into the other. Then swap roles.

![Two alternating shared-memory buffers](charts/10-double-buffering.png)

Our previous 8 KiB example would now require 16 KiB. Double buffering alone does not guarantee overlap; loads, computation and synchronization must be arranged so hardware can execute them concurrently.

### 8. How does one SIMD thread work? Is it by itself VLIW?

No. An individual SIMD thread is conceptually a scalar execution lane, not a VLIW processor.

![SIMD broadcasts one operation; VLIW bundles different operations](charts/11-simd-vs-vliw.png)

| | SIMD | VLIW |
|---|---|---|
| Parallelism | Data-level | Instruction-level |
| Instructions | Same operation across lanes | Multiple independent operations |
| Data | Different per lane | Different per operation |

A lane has its own registers, arithmetic execution resources, memory addresses and operands. Instruction execution is coordinated with other lanes in its SIMD-group.

**Think of a SIMD-group as 32 workers following one instruction stream, rather than 32 independent processors.**

### 9. Then how do you overlap load and multiply-add?

Issuing an instruction and completing it are different things. There are two main mechanisms.

**Within one SIMD-group:** a load sends a request to the memory system. Independent arithmetic may execute while that request is outstanding.

```cpp
next = A[i + 1];           // Request data.
result += current * b;     // Doesn't depend on next.
current = next;            // Wait if next isn't ready.
```

**Across SIMD-groups:** when one group is waiting for memory, the GPU scheduler can execute arithmetic instructions from another ready group.

![Overlap within a SIMD-group and latency hiding across SIMD-groups](charts/12-overlap-load-compute.png)

Double buffering provides the opportunity for overlap. Pipelining and GPU scheduling are what can actually realize it.

### 10. So it's superscalar?

Not necessarily. Pipelining and superscalar execution are different concepts.

![Single instruction issue with overlapping execution compared with dual issue](charts/13-pipelined-vs-superscalar.png)

- **SIMD:** executes one instruction across multiple data elements.
- **Pipelining:** overlaps instruction execution stages.
- **Superscalar:** issues multiple instructions per cycle.
- **Hardware multithreading:** switches between ready SIMD-groups to hide latency.

A GPU can combine all four. It can overlap memory loads and multiply-adds even if a scheduler is single-issue, because the memory and arithmetic hardware can operate independently.

### 11. What specifically is Apple Metal vs. CUDA?

For an Apple M4 Pro versus NVIDIA RTX 3090, the fundamental execution models are quite similar.

![Simplified Apple GPU shader core and NVIDIA Ampere SM](charts/14-apple-vs-cuda.png)

NVIDIA publishes the Ampere SM architecture with four warp schedulers and four dispatch units per GA10x SM. Apple describes separate arithmetic and memory pipelines, but publishes less detail about per-scheduler instruction-issue width.

| Feature | Apple Metal / GPU | NVIDIA CUDA / GPU |
|---|---|---|
| Execution group | SIMD-group | Warp |
| Group width | 32 threads on M4 | 32 threads |
| Memory-sharing group | Threadgroup | Thread block |
| Hardware execution unit | Shader core | Streaming multiprocessor (SM) |
| Execution model | SIMD | SIMT |
| Pipelining | Yes | Yes |
| Hardware multithreading | Yes | Yes |
| Matrix acceleration | SIMD-group matrix operations | Tensor Cores |

Both can execute different kinds of instructions concurrently, including instructions from different SIMD-groups or warps. Apple describes overlapping FP16, FP32 and integer operations from multiple groups in its M3-generation architecture. Metal does not specify the precise M4 instruction-issue width.

**The useful mental model for both is a heavily multithreaded, pipelined SIMD-style processor with specialized execution units.**

---

### References

- [Apple: Creating threads and threadgroups](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups)
- [Apple: Metal feature-set tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)
- [Apple: Explore GPU advancements in M3 and A17 Pro](https://developer.apple.com/videos/play/tech-talks/111375/)
- [NVIDIA: Ampere GA102 architecture whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)
- [NVIDIA: CUDA advanced kernel programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)

The charts are explanatory sketches, and timing diagrams are illustrative.

