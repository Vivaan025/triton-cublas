# Learnings

What we found, good and bad, including the predictions that turned out wrong
and the bugs along the way.

## Positive

1. **One line of `tl.dot` reached about 95% of cuBLAS.** Kernel 2's first
   measurement was 205.4 TFLOPS against cuBLAS's 216.2 at N=4096. At the same
   stage the original blog was at 317 of 716 TFLOPS on the H100.

2. **Kernel 2's output is bit-identical to cuBLAS.** `rel err` is exactly
   0.0 at every size, in every run. The reading given for this: cuBLAS runs
   the same `mma` instruction and walks k in the same order, so both round
   identically. That is an inference, not something that was verified.

3. **Pipelining (`num_stages`) is worth about 4% at N=4096.** In the sweep,
   best with `stages=1` was 205.0 and best with `stages=3` was 214.1. Four
   stages gave nothing more. In the `final.py` ladder: 95.1% to 99.8% at
   N=4096, and 88.3% to 92.1% at N=8192.

4. **Tile order matters a lot at large sizes.** At N=8192, `GROUP_M=1` gave
   93.8% of cuBLAS and `GROUP_M=64` gave 102.7%, with the same math, the same
   instructions and the same answer. This was the first win over cuBLAS.

5. **Telling the compiler the matrix size (`N: tl.constexpr`) gave about
   +1.6% at both N=4096 and N=8192.** This is what took N=4096 past cuBLAS
   (99.7% to 101.3%).

6. **The lookup table for tile order costs nothing.** Kernel 5 with the
   grouped order from a table matched Kernel 4 at every size (101.2%, 103.2%, 95.9%).

7. **Hilbert order works at every size without a setting to tune.** At
   N=16384 the grouped order with `GROUP_M=64` (tuned at 8192) dropped to
   95.9% while Hilbert gave 100.6%.

8. **Per-size tuning mattered.** N=2048 chose a 64x64 tile; N=8192 and
   N=16384 chose 128x128. The first sweep at N=4096 had no 128x128 setting in
   its top 10.

9. **Final result:** the tuned kernel beat cuBLAS at N = 2048, 4096, 8192
   and 16384 under both timing methods, in `tune.py` and again in `final.py`.
   In `final.py` the worst of 20 rounds was above 100% at all four sizes for
   both timing methods.

10. **Paired, back-to-back timing gives tight numbers.** For example N=16384
    in `final.py`: worst 103.4%, best 103.5% over 20 rounds.

## Negative

1. **At N=512 and N=1024 cuBLAS wins.** `final.py`: 60.1% (back-to-back) and
   82.1% (single) at N=512; 99.3% and 85.7% at N=1024. The explanation given:
   at these sizes a multiply takes only microseconds, about the same as the
   cost of starting a Triton kernel from Python.

2. **The store cache hints (`.wt`, `.cs`) did nothing.** Same numbers as no
   hint at N=4096 and N=8192. The original blog reports a gain from the same idea on the H100.

3. **Tile order does nothing at N=4096.** Every `GROUP_M` value sat between
   98.6% and 98.9%.

4. **Bigger tiles did not help at N=4096**, unlike in the original blog.
   Nothing with a 128x128 or larger tile was in the sweep's top 10, and 4
   warps beat 8. The explanation given: the 5090's `mma` instruction is
   always 16x8, so a bigger tile does not unlock a bigger instruction.

5. **A fixed band height is only right for one size.** `GROUP_M=64` was best
   at N=8192 and lost to cuBLAS by 4% at N=16384. `GROUP_M=128` at N=8192
   also fell to 94.6%.

6. **Hilbert does not beat a well-tuned grouped order.** At N=8192 grouped
   was 103.2% and Hilbert 102.4%. In `tune.py` the winner was a grouped order
   at five of six sizes, usually by a small amount.

7. **Measurements drift between runs.** The same Kernel 2 code read 205.4 and
   then 196.0 TFLOPS at N=4096. The margin at N=8192 for the same kernel read
   102.7% in one session and 101.4 to 101.6% in another. cuBLAS itself read
   between about 202 and 216 at N=4096 across the session.

8. **Part of the early gap was the stopwatch.** At N=4096, Kernel 3 read
   98.9% with single-call timing and 99.7% with ten back-to-back calls. About
   0.8% was the cost of starting the kernel from Python (about 5 microseconds per call).

9. **Triton exposes fewer levers than CUDA.** The original blog's barriers,
   thread-block clusters, TMA multicast and async stores have no equivalent
   that we could control from Triton.

## About the hardware

- The 5090, through Triton 3.6, uses `mma.sync` (16x8 per instruction, one
  warp), not the H100's `wgmma` (up to 64x256, four warps).
- cuBLAS on this 5090 is about 203 to 216 TFLOPS at N=4096. The original blog
  reports 716 on an H100. The two are not comparable; all percentages here
  are against cuBLAS on the same 5090.
- **Power** (`final.py`): at N=4096, 8192 and 16384 both cuBLAS and our kernel
  drew 575 W, which is the cap `nvidia-smi` shows. At N=2048 cuBLAS drew 475 W
  and ours 575 W. At N=1024: 387 W and 364 W. At N=512: 252 W and 184 W.
  Highest temperature seen was 79 C.

## Predictions and explanations that were wrong

1. **"Kernel 1 will be a tiny fraction of cuBLAS."** It came out at 65.1
   TFLOPS, 30% of cuBLAS.
2. **"The 65 TFLOPS is probably ordinary fp32 math."** The PTX showed a
   tensor-core instruction in `tf32` mode. Triton had recognised the
   multiply-then-sum pattern and replaced it.
3. **"Kernel 1's error comes from tf32 dropping precision."** Kernel 0 uses
   no tensor cores and shows the same error (7.2e-04 at N=4096), so tf32 is
   not the cause. Corrected explanation: tf32 keeps 10 fraction bits and fp16
   has 10, so nothing is lost on our inputs; the error is one fp16 rounding
   step at the final store (values near 350, where fp16 steps are 0.25, give
   0.25 / 350 = about 7e-4), caused by adding the terms in a different order
   than cuBLAS.
4. **The statement that the 5090's ordinary fp32 ceiling is around 105 TFLOPS**
   was from memory and was never verified.

Predictions that held: tile order would matter more at N=8192 than at N=4096;
cuBLAS would win at N=512 and N=1024; the 5090 would not use `wgmma`.

## Bugs along the way

| Where | What | How it showed |
|---|---|---|
| `k1_naive.py` | `grid = ...` left unfilled | `TypeError: object of type 'ellipsis' has no len()` |
| `k2_dot.py` | Kernel and wrapper still named `matmul_kernel1` / `matmul1` | Would have been an `ImportError` (caught in review before running) |
| `k2_dot.py` | `prod = tl.dot(a, b, acc)`: the result was thrown away, `acc` stayed zero | Would have run with no error and `rel err` about 1.0 (caught in review) |
| `bench.py` | `matmul2` imported but not added to `KERNELS` | Kernel 2 would not have been timed (caught in review) |
| `k0_naive.py` | Leftovers from Kernel 1: `BK` still used, old 3D loop body, wrapper calling `matmul_kernel1` | Caught before running |

## What must be said next to the numbers

1. cuBLAS is a general library. Our kernel handles square, power-of-two
   matrices only, is recompiled for each size, and was tuned per size.
2. The margin moves about a point between sessions, so quote ranges.
3. Report both timing methods and explain the launch cost.
4. One GPU, one driver, one Triton version.
5. We use fp16 (the original blog uses bfloat16) and all matrices are
   row-major (the original stores B and C column-major).
6. The cuBLAS number is not comparable with the H100 post.

## Not yet done

- A second run of `final.py` at a different time.
- The L2 hit rate. Nsight Compute (`ncu`) was refused on the GPU box with
  `ERR_NVGPUCTRPERM`: reading GPU performance counters needs admin rights
  there. It was not worked around. So the blog cannot quote an L2 hit rate;
  the tile-order result can only be described as consistent with better L2
  cache reuse (it appears only at sizes too large for the cache, with the
  same instructions and bit-identical output).

## Independent check with Nsight Systems (done 2026-12-05)

Kernel durations recorded by the GPU driver, cuBLAS and the tuned Kernel 5
taking turns, median of 33 runs each:

| N | cuBLAS kernel | ours | ours as % of cuBLAS speed |
|---|---|---|---|
| 2048 | 97,504 ns | 88,512 ns | 110.2% |
| 4096 | 627,938 ns | 618,753 ns | 101.5% |
| 8192 | 4,985,163 ns | 4,811,883 ns | 103.6% |

- This agrees with our own stopwatch (107.8%, 101.4%, 104.4% back-to-back in `final.py`).
- Each multiply is one cuBLAS kernel against one of ours; the only other
  kernel in the trace is the random-number kernel that fills the inputs. So
  the measured difference is not PyTorch overhead around cuBLAS.
- At N=2048 the lead is bigger than our stopwatch showed. Explanation given:
  Nsight leaves out the cost of starting the kernel from Python, which is higher for Triton.
- cuBLAS's kernel names:
  `cutlass_80_tensorop_f16_s16816gemm_relu_f16_128x128_32x4_nn_align8` at N=2048,
  `cutlass_80_tensorop_f16_s16816gemm_relu_f16_128x64_64x3_nn_align8` at N=4096 and 8192.
  Read with confidence: `cutlass` (NVIDIA's CUTLASS library), `_80_` (built
  for sm_80), `s16816` (the 16x8x16 tensor-core instruction, the same shape
  Triton emits for us). Read as likely: `128x64_64x3` = 128x64 tile,
  k-chunks of 64, 3 stages. The first `f16` and `relu` were not decoded.
- An independent published figure for cuBLAS fp16 on a 5090 to compare
  against. We do not have one.
