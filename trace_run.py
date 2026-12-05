"""A small, steady workload to run under Nsight.

    python trace_run.py both 4096        # cuBLAS and our kernel, taking turns
    python trace_run.py ours 8192 5      # only ours, 5 calls
    python trace_run.py cublas 8192 5    # only cuBLAS, 5 calls
    python trace_run.py ours 8192 5 grouped:1   # ours, with a chosen tile order

Under `nsys profile --trace=cuda`, the GPU driver records the start and end
of every kernel, independently of our own Python stopwatch.
"""
import sys
import torch

from bench import make_inputs
from tune import make_fn
from final import CONFIGS


def main():
    mode = sys.argv[1]                       # "cublas", "ours" or "both"
    n = int(sys.argv[2])
    calls = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    a, b = make_inputs(n)
    fns = {}
    if mode in ("cublas", "both"):
        fns["cublas"] = lambda: torch.matmul(a, b)
    if mode in ("ours", "both"):
        cfg = CONFIGS[n]                     # tuned Kernel 5 for this size
        if len(sys.argv) > 4:                # optional: override the tile order
            cfg = cfg[:5] + (sys.argv[4],)   # e.g. "grouped:1" or "hilbert"
        fns["ours"] = make_fn(a, b, cfg)

    # Warm-up: compile, set up cuBLAS, let the GPU reach full speed.
    for fn in fns.values():
        for _ in range(3):
            fn()
    torch.cuda.synchronize()

    # Take turns. Waiting after every call means each kernel runs alone on
    # the GPU, so its recorded duration is its own.
    for _ in range(calls):
        for fn in fns.values():
            fn()
            torch.cuda.synchronize()

    print(f"done: mode={mode} N={n} calls={calls}")


if __name__ == "__main__":
    main()
