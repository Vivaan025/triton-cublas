# Triton vs cuBLAS on an RTX 5090: project journal

A record of what was done, measured and learned between 2026-12-02 and 2026-12-05.
Everything here is taken from the working session: the pasted benchmark outputs,
the code in this repo, and the explanations given along the way. Nothing was
measured again or added for this write-up.

## Goal

Rebuild the idea of Pranjal Shankhdhar's post "Outperforming cuBLAS on H100: a
Worklog" (a CUDA matmul kernel built step by step), but written in Triton
and run on an RTX 5090. The blog itself will be written later inside hpc-studio.

## Files

| File | What is in it |
|---|---|
| [01-setup.md](01-setup.md) | Machine, versions, workflow, how we measure |
| [02-kernels.md](02-kernels.md) | Each kernel (k0 to k5): the idea, what changed, its numbers |
| [03-results-by-stage.md](03-results-by-stage.md) | Every benchmark output, in the order it was produced |
| [04-learnings.md](04-learnings.md) | What worked, what did not, predictions that were wrong, bugs |
| [05-decisions.md](05-decisions.md) | Each decision and why it was taken |
| [06-questions-and-answers.md](06-questions-and-answers.md) | The check questions asked at each step, with answers |

## Where things stand (as of the last run, `final.py`, 2026-12-05)

Tuned Triton kernel against cuBLAS on the same RTX 5090, median of 20 paired rounds:

| N | 10 back-to-back calls | single call | Result |
|---|---|---|---|
| 512 | 60.1% | 82.1% | cuBLAS faster |
| 1024 | 99.3% | 85.7% | cuBLAS faster |
| 2048 | 107.8% | 104.2% | Triton kernel faster |
| 4096 | 101.4% | 100.6% | Triton kernel faster |
| 8192 | 104.4% | 103.3% | Triton kernel faster |
| 16384 | 103.4% | 103.4% | Triton kernel faster |

## Progress

- Done: Steps 0 to 9, and the first run of Step 10 (`final.py`).
- Open:
  - Run `final.py` a second time at a different moment to confirm the results repeat.
  - Independent timing check with Nsight Systems (`nsys`): done on 2026-12-05
    at N = 2048, 4096, 8192. The driver-recorded kernel times agree with our
    stopwatch (110.2%, 101.5%, 103.6% of cuBLAS speed). See the last section
    of [03-results-by-stage.md](03-results-by-stage.md).
  - Nsight Compute (`ncu`) for the L2 hit rate: attempted on 2026-12-05 and
    refused with `ERR_NVGPUCTRPERM` (the user does not have permission to
    access GPU performance counters). Not worked around; it needs the
    machine owner's admin rights. No L2 hit-rate number exists for this project.
  - Step 11: write the blog in hpc-studio.
