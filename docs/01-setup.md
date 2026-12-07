# Setup

## Machine and versions

From `nvidia-smi` and the script headers on the GPU box:

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32607 MiB |
| Power cap shown by `nvidia-smi` | 575 W |
| Driver | 595.99.02 |
| CUDA version shown by `nvidia-smi` | 13.2 |
| PyTorch | 2.11.0+cu130 |
| Triton | 3.6.0 |
| Python | 3.12 |

From `torch.cuda.get_device_properties(0)` on the GPU box:

| Field | Value |
|---|---|
| major, minor | 12, 0 |
| multi_processor_count | 170 |
| total_memory | 33661911040 (32102 MB) |
| L2_cache_size | 100663296 (96 MB) |
| warp_size | 32 |
| max_threads_per_block | 1024 |
| max_threads_per_multi_processor | 1536 |
| regs_per_multiprocessor | 65536 |
| shared_memory_per_block | 49152 |
| shared_memory_per_block_optin | 101376 |
| shared_memory_per_multiprocessor | 102400 |
| memory_bus_width | 512 |
| clock_rate | 2422000 |
| memory_clock_rate | 14001000 |

The GPU also drives a desktop (Xorg, gnome-shell and VS Code were listed as
GPU processes, about 662 MiB in use when idle).

Every run prints a harmless `FutureWarning` about the `pynvml` package. It is ignored.

## Workflow

1. Edit code only in the local Windows repo.
2. Commit and push to GitHub.
3. On the 5090 box: `git pull`, then run.
4. Paste the output back. Fixes go through step 1 again; nothing is edited on the GPU box.

Triton is not installed on the Windows machine (the editor warns "Import triton
could not be resolved"); it only runs on the GPU box.

## Data type and inputs

- fp16 inputs, fp32 accumulation, fp16 output.
- A and B are N x N, filled with normal(0, 1) values from a fixed seed.
- All matrices are row-major (PyTorch default).
- N must be divisible by the tile sizes; there is no edge handling.

## How we measure

Files: `bench.py` (stopwatch and helpers), `compare.py` (fair race), `sweep.py`
and `tune.py` (search for settings), `final.py` (all blog numbers in one run),
`inspect_ptx.py` (look at the generated PTX).

- **TFLOPS** = `2 * N^3 / seconds / 1e12`.
- **Synchronize** before starting and after finishing each measurement, because
  GPU calls return before the work is done.
- **Warm-up** calls are run first and thrown away.
- **Median** of the runs is reported.
- **Correctness**: every kernel's output is compared with `torch.matmul`
  (cuBLAS). `rel err` = largest absolute difference divided by the largest
  absolute value of the reference, computed in fp32. Pass if below `1e-2`.
- **Interleaved (paired) rounds** (from Step 4 on): the kernels take turns,
  round after round, so that GPU drift hits all of them equally. From Step 6b
  on, each kernel is compared with cuBLAS measured in the same round, and the
  median, worst and best percentage over the rounds are printed.
- **Back-to-back calls** (from Step 7 on): `inner=10` queues ten calls and
  waits once at the end, which hides the fixed cost of starting a kernel from
  Python. `inner=1` is the single-call timing. `final.py` reports both.
- **Power**: `final.py` reads `nvidia-smi` power draw and temperature from a
  helper thread while a kernel runs in a loop for about 4 seconds.

## Scripts and what they print

| Script | Purpose |
|---|---|
| `bench.py` | cuBLAS, k0, k1, k2 at N = 1024, 2048, 4096 (simple, not interleaved) |
| `inspect_ptx.py` | Counts `mma` / `fma` in each kernel's PTX and prints the first `mma` line |
| `sweep.py` | 216 settings of Kernel 2 at N=4096, then the top 5 re-measured interleaved |
| `compare.py` | Interleaved race of a chosen set of kernels (edited at each step) |
| `tune.py` | Per-size search with Kernel 5, then a paired race against cuBLAS |
| `final.py` | Kernel ladder at N=4096 and 8192, final table at all sizes, power draw |
