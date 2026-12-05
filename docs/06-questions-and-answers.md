# Questions and answers

The check questions asked at each step, with the answers that were given.
The last section holds the questions asked the other way round.

---

## Step 1: the stopwatch

**Q. If you deleted both `synchronize()` calls, would the measured TFLOPS be too high or too low?**
Far too high. `A @ B` only hands the job to the GPU and returns in
microseconds. Without waiting, the clock stops while the GPU is still working,
so the time is tiny and TFLOPS = work / time comes out absurdly large.

**Q. In `2·M·N·K`, where does the 2 come from?**
One output element is a row of A times a column of B: K multiplications and
about K additions, so 2K operations. There are M·N elements, giving 2·M·N·K.

**Q. Why do we discard the first few runs, and which one-time cost is much bigger for Triton than for cuBLAS?**
The first calls pay one-time costs: library setup, memory allocation, the GPU
ramping up its clock. For Triton the big one is compilation: it turns the
Python into GPU code the first time the kernel is called, which takes seconds.

**Q. Two correct kernels give results differing in the last digits. Why is that not a bug?**
Floats have limited precision, so every addition rounds a little, and
`(a + b) + c` can differ from `a + (b + c)` in the last digit. Two kernels sum
the same K terms in different orders, so they round differently.

**Q. 19 runs near 10 ms and one at 40 ms. What do the median and the mean report?**
Median = 10 ms. Mean = (19·10 + 40) / 20 = 11.5 ms. The 40 ms run was
something else disturbing the machine, so the median describes the kernel better.

**Q. In `time_fn` there is a `synchronize()` before `t0` as well. What could go wrong without it?**
Leftover work from an earlier call could still be running and would get
billed to this measurement.

**Q. Why is `lo` computed from `max(times)`?**
TFLOPS = work / time, so the longest time gives the lowest TFLOPS.

**Q. If N doubles from 2048 to 4096, by what factor does the work grow?**
Work is 2·N³, so 8 times the work, and 8 times the time at the same TFLOPS.

---

## Step 2: Kernel 1

**Q. For N=4096 and the default block sizes (32, 32, 8), how many programs launch and how many loop iterations each?**
128 x 128 = 16,384 programs; each loops 4096 / 8 = 512 times.

**Q. Program `pid_m = 2, pid_n = 5` with 32x32 tiles: which rows and columns of C?**
Rows 64 to 95, columns 160 to 191.

**Q. Why does the address of `A[i][k]` use `i * N + k`? What if you wrote `i + k`?**
Memory is one long line with rows laid end to end, so row `i` starts `i * N`
elements in. With `i + k`, `A[0][1]` and `A[1][0]` would both point at address 1.

**Q. In the product's entry `[i, k, j]`, what got multiplied, and why does summing over axis 1 give a matmul?**
`A[i][k] * B[k][j]`. Summing over k gives `C[i][j]`, which is the definition of matmul.

**Q. Why accumulate in float32 and convert to float16 only at the store?**
fp16 holds about 3 decimal digits and tops out near 65,504. Adding 4096 small
terms into an fp16 total would pile up rounding error; fp32 keeps the sum
accurate until the single final rounding.

---

## Step 3: PTX and Kernel 2

**Q. For k1, do you expect the `mma` count to be zero or non-zero, and what would each mean?**
It was non-zero, meaning the speed came from tensor cores.

**Q. `tl.dot(a, b, acc)` takes fp16 inputs but an fp32 accumulator. Why is that a good deal?**
fp16 inputs halve the memory traffic and are what the tensor core is fastest
at, while the fp32 accumulator keeps 4096 additions accurate.

**Q. With `BM=64, BN=64, BK=32` at N=4096, how many programs and iterations?**
64 x 64 = 4,096 programs, 128 iterations each: fewer programs, each doing more work.

**Q. (From the code review) The `prod = tl.dot(a, b, acc)` bug gives no error message. Which column would have caught it?**
The `rel err` column: the kernel would have written zeros into C and shown a
`rel err` of about 1.0 with `FAIL`. That is why every kernel is checked against cuBLAS.

---

## Step 3b: Kernel 0

**Q. Kernel 2 is bit-identical to cuBLAS but Kernel 1 is not. Why does Kernel 1 have an error?**
First explanation given (tf32 drops precision) was wrong. Kernel 0 uses no
tensor cores and shows the same error. tf32 keeps 10 fraction bits and fp16
has 10, so nothing is lost. The error is one fp16 rounding step at the final
store: near 350, fp16 only represents multiples of 0.25, and 0.25 / 350 is
about 7e-4. Kernels 0 and 1 add the terms in a different order than cuBLAS,
land a hair apart in fp32, and sometimes round to neighbouring fp16 values.

**Q. A 64x64 tile, 16x8 per `mma`: how many instructions per 16-wide k slice? Compare with the PTX count of 16.**
32 instructions per slice, and `BK=32` is two slices, so 64. The PTX shows 16
because it is the code for one warp, and four warps share the tile: 64 / 4 = 16.

**Q. Which load is slower in Kernel 0, `A[rows, k]` or `B[k, cols]`?**
`A[rows, k]`. Its 32 elements sit in 32 different rows, each 8 KB apart,
while `B[k, cols]` is 32 neighbours in 64 bytes.

**Q. `a[:, None]` is `(32, 1)` and `b[None, :]` is `(1, 32)`. What is their product?**
Shape `(32, 32)`; entry `[i, j]` is `A[row_i][k] * B[k][col_j]`.

---

## Steps 4 and 5: the sweep

**Q. A 128x128 tile has 16,384 accumulator values. Registers per thread with 4 warps and with 8?**
16,384 / 128 threads = 128 each with 4 warps; 64 each with 8.

**Q. With `num_stages=1`, what are the tensor cores doing during a load? How does 3 change it?**
With 1 stage they sit idle during each load. With 3 they compute while the
next chunks are already loading.

**Q. Why time cuBLAS and the finalists in alternating rounds?**
Alternating rounds spread drift evenly across all contestants.

**Q. Why is 99.0% from Table 3 more believable than 214.1 in Table 1?**
Like timing two runners: one in the cool morning and one in the hot
afternoon tells you nothing; side by side in the same weather does. The GPU
heats up and its speed changes. In Table 1 each setting was timed once, at a
different moment, and cuBLAS at yet another moment. In Table 3 cuBLAS and the
kernel took turns, seconds apart, ten times over, so the gap between them is
real. In Table 3 cuBLAS itself read 212.0; comparing our 214.1 from Table 1
against that would have wrongly claimed a win.

---

## Step 6: tile order

**Q. Trace the remap for a 4x4 grid with `GROUP_M=2`: what does `pid = 5` give?**
From the example given with the question: `pid = 5` is tile `(1, 2)`.
(ids 0 to 7 are (0,0) (1,0) (0,1) (1,1) (0,2) (1,2) (0,3) (1,3).)

**Q. Programs 0 to 3 run together. How many A strips and B strips do they need, grouped versus along the top row?**
Grouped: 2 A strips and 2 B strips, 4 in total. Top row: 1 A strip and 4 B
strips, 5 in total. Small on a 4x4 toy grid, large on the real grid.

**Q. Why would ordering matter more at N=8192 than at N=4096?**
At 4096 each matrix is 32 MB, small enough that the needed data stays in the
cache whatever the order. At 8192 each is 128 MB, too big, so order decides what is in it.

**Q. `GROUP_M=128` at N=8192 means the band is as tall as the matrix. What order is that?**
Walking straight down each column: neighbours share a B strip but every
program needs a different A strip. It is the row-by-row problem turned sideways.

**Q. Why is a worst round of 100.3% a stronger claim than a median of 101% with a worst round of 98%?**
A worst round above 100% means it won every time; a good median with a bad
worst round means it only wins on average.

**Q. What do you expect at N=2048?**
Each matrix is 8 MB, which fits even more easily than at 4096, so ordering should do nothing.

---

## Step 7: launch cost

**Q. Why does the starting cost hurt more at N=1024 than at N=8192?**
It is a fixed few microseconds. At N=1024 one multiply takes about 25
microseconds, so it is a big slice; at N=8192 one takes about 5,000, so it is
under 0.1%. Like a 5-minute walk to your car: it ruins a 10-minute drive but
does not matter on a 10-hour one.

**Q. With ten calls queued back to back, what is the GPU doing while Python prepares call 2?**
Still computing call 1. By the time call 1 finishes, calls 2 to 10 are
already queued, so the GPU never waits for Python. Only the first call pays
the cost, spread over ten.

**Q. `GROUP_M=1` and `GROUP_M=128` are both bad at N=8192. What goes wrong in each?**
`GROUP_M=1`: tiles run along one row, sharing one A strip but each needing a
different B strip. `GROUP_M=128`: tiles run down one column, sharing one B
strip but each needing a different A strip.

---

## Step 7b: micro-optimizations

**Q. The launch cost was about 5 microseconds. Why 0.8% at N=4096 but almost nothing at N=8192?**
Answer offered: "because it already has warmed up during the 4096 run."
Correction: not warm-up; warm-up calls are thrown away at every size. It is
proportion. 5 out of about 650 microseconds is 0.8%; 5 out of about 5,000 is
0.1%. Like a ₹50 delivery fee on a ₹500 order versus a ₹50,000 one.

**Q. Why might writing C into the L2 cache slow down other programs?**
C's data takes up cache space, which can push out pieces of A and B that
other programs are about to need.

**Q. Why test "const N" alone, then add each hint, and not everything at once?**
If you switch everything on and get faster, you cannot tell which change did it.

---

## Step 8: Hilbert

**Q. Why is "Kernel 5 with the grouped table" in the race?**
It is a control, to separate "the table costs time" from "the order is different".

**Q. What happens in grouped ordering when one band finishes, and how does Hilbert avoid it?**
Grouped jumps from the end of one band back to the far edge for the next, so
tiles on either side of the jump share nothing. Hilbert only ever steps to a neighbour.

**Q. What is the downside of marking N as known at compile time?**
The kernel recompiles for every new N. It does not matter here because we
compile once per size and discard that time in warm-up.

---

## Step 9: per-size tuning

**Q. Why would the right band height change with matrix size?**
The band height sets how much of A and B a running batch touches, and what
fits in the cache depends on how big the strips are, which grows with N.

**Q. What could the two-phase shortcut miss?**
A tile shape that is mediocre with Hilbert but great with some grouped order
never reaches phase 2.

**Q. At N=512, why might a smaller tile be faster?**
A big tile makes only a handful of programs, leaving most of the GPU idle.

---

## Step 10: final run

**Q. At N=1024 you are at 99.4% back-to-back but 85.6% single-call. What does that gap say?**
At that size most of the difference is the cost of starting the kernel from
Python, not the GPU work. Once that cost is hidden, the kernel itself is
level with cuBLAS.

**Q. Why does the blog have to admit "tuned separately for each size"?**
Because cuBLAS did not get that advantage: it is one library that has to
work for any size without being told. A reader needs to know the comparison
is a tuned specialist against a generalist to judge the numbers.

**Q. If both draw close to maximum power at N=16384, what does that suggest?**
That the GPU is limited by power there, not by the kernel, so any kernel can
only gain a little: by doing the same work with less wasted effort.

---

## Questions asked the other way round

**Q. Explain what happened (after the sweep).**
Kernel 2 had been running on guessed settings. `sweep.py` tried 216
combinations of tile size, team size (`num_warps`) and how far ahead data is
ordered (`num_stages`), then re-measured the top 5 against cuBLAS in turns.
Result: 209.9 against 212.0 TFLOPS, 99.0%.

**Q. What is `compare.py` for?**
A fair race between kernels. It runs the contestants in turns, round after
round, and prints each one's speed and its percentage of cuBLAS. It does not
make anything faster; it only measures.

**Q. Am I limited by hardware? Can we still outrun cuBLAS and write the blog?**
The hardware is not the limit: cuBLAS runs on the same 5090, so the chip's
ceiling applies to both. Beating it was a real chance, not a sure thing. What
does limit us is that Triton gives fewer levers than CUDA. The blog works
either way ("outperforming" or "matching").

**Q. Did the cuBLAS number match the blog?**
No, and it should not. The blog's 716 TFLOPS is on an H100 with `wgmma`; ours
is about 203 to 216 on a 5090 with `mma`. What matters is that the comparison
is fair on our machine: same hardware, same moment; cuBLAS is on the
tensor-core path (Kernel 2 matches it bit for bit, Kernel 0 only reaches 12
TFLOPS); and both land at the same ceiling. No independent published figure
for cuBLAS fp16 on a 5090 was available to check against.

**Q. Can we use Nsight tracing to verify, because this is unbelievable?**
Yes. Nsight Systems (`nsys`) records a timeline with times taken by the GPU
driver, an independent stopwatch. Nsight Compute (`ncu`) reads hardware
counters such as the L2 hit rate and shows which kernel cuBLAS launches, but
slows the program so its timings are useless. What we already know: the
answer is bit-identical, every measurement waits for the GPU, and the margin
is small. What our stopwatch cannot rule out is PyTorch overhead around
cuBLAS; `nsys` checks that. First step: `which nsys ncu` on the GPU box.
Fallback if they are not installed: `torch.cuda.Event` timestamps.
