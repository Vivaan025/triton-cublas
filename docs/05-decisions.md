# Decisions and why

In the order they were taken.

## 1. Triton and an RTX 5090, with the H100 CUDA post as the model

- **Decision:** follow the structure of the original worklog (one kernel per
  step, a number for each) but in Triton.
- **Why:** that was the goal set at the start.
- **Consequence stated up front:** Triton chooses the low-level instructions
  itself, so several of the original steps (barriers, clusters, async stores)
  cannot be reproduced; and beating cuBLAS was not guaranteed.

## 2. Edit locally, push, pull on the GPU box, only run there

- **Why:** requested. It also keeps the two copies from drifting apart.

## 3. fp16 inputs with fp32 accumulation

- **Why:** it is the closest equivalent to the original blog's bfloat16 setup
  and is well supported by both Triton and cuBLAS. No data type was chosen
  when asked, so this default was used.

## 4. `torch.matmul` as the cuBLAS baseline

- **Why:** on GPU tensors it calls cuBLAS, so it needs no extra code.

## 5. Build the stopwatch before any kernel

- **Why:** every number in the blog comes from it; if it is wrong, everything is.
- **What it does:** synchronize before and after, warm-up runs thrown away,
  many runs, median, TFLOPS = 2·N³ / time, correctness check against cuBLAS.

## 6. Require N divisible by the tile size (no masks)

- **Why:** to keep the first kernels simple. Edge handling was left out.

## 7. Check "close", not "equal"

- **Why:** floating-point addition gives slightly different results depending
  on the order of the additions, and each kernel adds in a different order.

## 8. Read the PTX instead of guessing

- **Why:** Kernel 1 was far faster than predicted and there were two possible
  explanations. `inspect_ptx.py` showed which instructions Triton produced.
  It settled both that question and which tensor-core instruction a 5090 gets.

## 9. Add Kernel 0

- **Why:** Kernel 1 turned out to use tensor cores, so the ladder had no
  honest "no tensor cores" step. Kernel 0 processes one k at a time so there
  is no sum for the compiler to turn into a tensor-core instruction.

## 10. Sweep tile size, warps and stages together

- **Why:** Kernel 2 had been running with Triton's default `num_stages`, so
  it was already pipelined. One joint sweep gives both the blog's "bigger
  tiles" step and its "hide load latency" step: best with `stages=1`, and best overall.

## 11. Time kernels in alternating rounds

- **Why:** the same Kernel 2 read 205.4 and then 196.0 TFLOPS. A 5% wobble is
  larger than the remaining gap to cuBLAS. Taking turns makes drift hit every
  contestant equally.
- **Rule that came out of it:** only compare two numbers that were measured together.

## 12. Report median, worst and best round

- **Why:** a 0.9% lead from one table is not proof. If even the worst round
  is above 100%, the kernel won every round.

## 13. Test the tile order at both N=4096 and N=8192

- **Why:** the guess was that order would not matter at 4096 (each matrix is
  32 MB) and would at 8192 (128 MB each). The data confirmed it.

## 14. Extend GROUP_M to 64 and 128

- **Why:** the numbers were still rising at 32, the largest value tried.
  64 turned out to be the peak at N=8192 and 128 fell off.

## 15. Time ten back-to-back calls

- **Why:** to find out whether the steady 1% gap at N=4096 was in the kernel
  or in the cost of starting it from Python. Most of it was the launch cost.
- **Kept afterwards because** it gives tighter numbers. Both methods are
  reported, since cuBLAS gets the same treatment in each.

## 16. Micro-optimizations tested one at a time

- **Why:** if everything is switched on at once and it gets faster, you
  cannot tell which change did it. This showed that const N gave the whole
  gain and the store hints gave none.

## 17. Tile order as a lookup table

- **Why:** a Hilbert formula is awkward to write inside a kernel. A table
  built in Python lets any order run with the same kernel.
- **Control added:** the grouped order run through the table, to separate
  "the table costs time" from "the order is different".

## 18. Hilbert over square cells

- **Why:** a Hilbert curve needs a square grid and the tile grid is not
  square (with 64x128 tiles there are twice as many tile rows as columns).

## 19. Tune every size separately, in two phases

- **Why:** all settings had been tuned at N=4096 and reused; the final chart
  spans many sizes, and small matrices were expected to want smaller tiles.
- **Two phases** (tile/warps/stages with Hilbert first, then every order on
  the top 3) to keep the number of compiles manageable.
- **Known shortcut:** a tile shape that is mediocre with Hilbert but great
  with some grouped order never reaches phase 2.
- **Phase 3** re-measures the winner against cuBLAS in fresh paired rounds.

## 20. One script for all blog numbers (`final.py`)

- **Why:** the ladder numbers came from different days. For the blog they
  should come from a single run. It also records power draw, because the
  original blog says large sizes are limited by power.
- **Plan:** run it more than once, at different times; a result that shows
  up every time can be published.

## 21. Verify with Nsight before publishing

- **Why:** the result felt too good, and a second kind of stopwatch is the
  right check. `nsys` times the GPU kernels independently of Python; `ncu`
  explains why (L2 hit rate) but its timings are not usable.
- **Status:** not done yet. To be done after `final.py`, not during it,
  so the timings are not disturbed. Whether the tools are installed has not been checked.

## 22. How to word the claims

- Quote the median with the worst and best round.
- Say "won every round" only when the worst round is above 100%.
- Quote ranges across sessions, not a single number.
- State claims per matrix size.
- State the title honestly whichever way it lands ("outperforming" or "matching").
