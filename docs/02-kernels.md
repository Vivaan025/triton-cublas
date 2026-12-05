# The kernels

All kernels share one structure, the same as the recap in the original blog:

- One Triton program computes one `BM x BN` tile of C.
- It keeps a `BM x BN` accumulator in fp32.
- It walks along k in chunks, loading a piece of A and a piece of B per chunk
  and adding their product to the accumulator.
- At the end it stores the accumulator into C as fp16.

Single-session numbers below are from the ladder in `final.py` (2026-12-05,
10 rounds, 10 back-to-back calls per measurement), as percent of cuBLAS.

| Kernel | File | N=4096 | N=8192 |
|---|---|---|---|
| cuBLAS (`torch.matmul`) | | 207.5 TFLOPS = 100% | 210.7 TFLOPS = 100% |
| k0 no tensor core | `k0_naive.py` | 11.8 TFLOPS, 5.7% | 10.7 TFLOPS, 5.1% |
| k1 tf32 (compiler) | `k1_naive.py` | 62.0, 29.9% | 49.3, 23.4% |
| k2 `tl.dot`, defaults | `k2_dot.py` | 199.3, 96.0% | 154.5, 73.4% |
| k2 tuned tile, 1 stage | `k2_dot.py` | 197.5, 95.1% | 186.0, 88.3% |
| k2 tuned tile, 3 stages | `k2_dot.py` | 207.1, 99.8% | 194.2, 92.1% |
| k3 grouped order | `k3_grouped.py` | 207.2, 99.8% | 214.5, 101.7% |
| k4 const N | `k4_micro.py` | 210.3, 101.4% | 217.3, 103.2% |
| k5 Hilbert order | `k5_order.py` | 210.3, 101.4% | 215.3, 102.3% |

"Tuned tile" in the ladder means `BM=64, BN=128, BK=32, num_warps=4`.

---

## k0: no tensor cores (`k0_naive.py`)

- **Idea:** handle one k at a time. For each k, load column k of A for the
  tile's rows (a vector of `BM` values) and row k of B for the tile's columns
  (a vector of `BN` values), and add their outer product to the accumulator.
- **Why it exists:** Kernel 1 was meant to be the "no tensor cores" kernel but
  the compiler turned it into a tensor-core kernel (see k1). k0 removes the
  "multiply then sum over k" pattern so the compiler cannot do that.
- **PTX:** `{'mma': 0, 'fma': 4, 'mul.f32': 0, 'add.f32': 0}`. No tensor-core instruction.
- **Defaults:** `BM=32, BN=32`.
- **First measurement:** 11.9 TFLOPS at N=4096 (cuBLAS 215.3 in that run), rel err 7.2e-04.

## k1: hand-written multiply and sum (`k1_naive.py`)

- **Idea:** per chunk of `BK` along k, build every product
  `a[i][k] * b[k][j]` as a 3D block of shape `(BM, BK, BN)` in fp32 and sum
  over the k axis.
- **What happened:** Triton recognised the pattern and emitted a tensor-core instruction:
  `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`
- **PTX:** `{'mma': 2, 'fma': 0, 'mul.f32': 0, 'add.f32': 0}`.
- **Defaults:** `BM=32, BN=32, BK=8`.
- **First measurement:** 65.1 TFLOPS at N=4096 (cuBLAS 216.6), rel err 7.2e-04.

## k2: `tl.dot` (`k2_dot.py`)

- **Change from k1:** drop the casts to fp32 and replace the multiply-and-sum
  with one line, `acc = tl.dot(a, b, acc)`. Inputs stay fp16, accumulator stays fp32.
- **PTX:** `{'mma': 16, 'fma': 0, 'mul.f32': 0, 'add.f32': 0}`, first line
  `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
- **Reading the instruction name:** `m16n8k16` = a 16x16 piece of A times a
  16x8 piece of B gives a 16x8 piece of C. `f32.f16.f16.f32` = fp32 result,
  fp16 A, fp16 B, fp32 accumulator. `sync` = the thread waits for the result.
  It runs on one warp (32 threads).
- **Defaults:** `BM=64, BN=64, BK=32`. Compiler options (`num_warps`,
  `num_stages`) can be passed through.
- **First measurement:** 205.4 TFLOPS at N=4096 (cuBLAS 216.2), rel err 0.0e+00.
  The next run of the same code read 196.0 (cuBLAS 215.3).
- **Output matches cuBLAS bit for bit** (rel err exactly 0) in every run.

### Tuning k2 (`sweep.py`)

216 combinations at N=4096: `BM, BN` in {64, 128, 256}, `BK` in {16, 32, 64},
`num_warps` in {4, 8}, `num_stages` in {1, 2, 3, 4}.

- Winner: `BM=64, BN=128, BK=32, warps=4, stages=3`.
- Interleaved against cuBLAS: 209.9 vs 212.0 TFLOPS = 99.0%.
- Best with `stages=1`: 205.0; best with `stages=3`: 214.1 (same pass).

## k3: grouped tile order (`k3_grouped.py`)

- **Change from k2:** a 1D grid (one id per tile) and ten lines that turn the
  id into a tile row and column, filling a band of `GROUP_M` tile rows at a
  time, going down the band first and then stepping across. The loop and the
  store are unchanged.
- **Why:** tiles that run together then sit in a compact block of C, so they
  share strips of both A and B in the L2 cache.
- **Result at N=8192** (20 paired rounds, single call): `GROUP_M=1` 93.8%,
  `8` 98.4%, `16` 101.0%, `32` 102.1%, `64` 102.7%, `128` 94.6%.
- **Result at N=4096:** no effect; every setting between 98.6% and 98.9%.

## k4: micro-optimizations (`k4_micro.py`)

- **Change 1:** `N` is marked `tl.constexpr`, so the matrix size is known at
  compile time. One compile per matrix size.
- **Change 2:** an optional cache hint on the final store (`STORE_MOD`):
  `""`, `".wt"` or `".cs"`.
- **Result** (20 paired rounds, 10 back-to-back calls), k3 then k4:
  - N=4096: 99.7% to 101.3%
  - N=8192: 101.6% to 103.2%
- The store hints gave the same numbers as no hint (101.3% and 103.2%).

## k5: tile order from a lookup table (`k5_order.py`)

- **Change from k4:** the tile order is no longer a formula in the kernel.
  Python builds a table once (cached) listing which tile each program id
  computes; the kernel loads its two numbers from it.
- **Orders available:** `"hilbert"`, `"grouped"` (band of 64), `"grouped:G"`.
- **Hilbert on a non-square tile grid:** neighbouring tiles are glued into
  square cells and the curve runs over the cells.
- **Checked locally:** both orders visit every tile exactly once for every
  tile shape used.
- **Result** (20 paired rounds, 10 back-to-back calls, tile 64x128):

| | N=4096 | N=8192 | N=16384 |
|---|---|---|---|
| k4 grouped (`GROUP_M=64`) | 101.2% | 103.2% | 95.9% |
| k5 grouped via table | 101.2% | 103.2% | 95.9% |
| k5 Hilbert | 101.3% | 102.4% | 100.6% |

### Per-size tuning of k5 (`tune.py`)

Winning settings per size (BM, BN, BK, warps, stages, order):

| N | Setting |
|---|---|
| 512 | 32, 64, 32, 4, 4, grouped:32 |
| 1024 | 128, 64, 32, 8, 3, grouped:8 |
| 2048 | 64, 64, 64, 4, 3, grouped:16 |
| 4096 | 64, 128, 32, 4, 3, hilbert |
| 8192 | 128, 128, 32, 4, 3, grouped:32 |
| 16384 | 128, 128, 32, 4, 3, grouped:16 |

These are the `CONFIGS` used by `final.py`.
