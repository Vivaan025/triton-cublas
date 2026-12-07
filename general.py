"""One kernel, one set of settings, every size.

The numbers in final.py come from a kernel that is recompiled and re-tuned for
each matrix size. This script asks the stricter question: how does ONE fixed
configuration do across all sizes?

Three contestants take turns at each size:
  cublas        torch.matmul
  one kernel    k6: N passed at run time, compiled once, same settings everywhere
  one config    k5: same settings everywhere, but N known at compile time

Run on the GPU box:  python general.py 2>&1 | tee general.log
"""
import statistics
import torch
import triton

from bench import make_inputs, time_fn, tflops, check
from k5_order import matmul5
from k6_general import matmul6

# One configuration for all sizes: the Hilbert order needs no per-size tuning.
FIXED = dict(BM=64, BN=128, BK=32, order="hilbert", num_warps=4, num_stages=3)
SIZES = [512, 1024, 2048, 4096, 8192, 16384]


def race(n, inner, rounds=20, runs=5):
    a, b = make_inputs(n)
    calls = {
        "cublas": lambda: torch.matmul(a, b),
        "one kernel": lambda: matmul6(a, b, **FIXED),
        "one config": lambda: matmul5(a, b, **FIXED),
    }
    c_ref = calls["cublas"]()
    errs = {name: check(call(), c_ref) for name, call in calls.items()}

    per_round = {name: [] for name in calls}
    for _ in range(rounds):
        for name, call in calls.items():
            per_round[name].append(
                statistics.median(time_fn(call, warmup=1, runs=runs, inner=inner)))

    out = {}
    base = per_round["cublas"]
    for name, ts in per_round.items():
        pct = [100 * x / y for x, y in zip(base, ts)]
        out[name] = (tflops(n, statistics.median(ts)), statistics.median(pct),
                     min(pct), errs[name])
    return out


def main():
    print(f"torch {torch.__version__} | triton {triton.__version__} | "
          f"{torch.cuda.get_device_name(0)}")
    print(f"fixed settings: {FIXED}")
    for inner in (10, 1):
        print(f"\n== {inner} call(s) per measurement, 20 paired rounds ==")
        print(f"{'N':>6} {'cublas':>7} | {'one kernel':>10} {'med%':>6} {'worst':>6} | "
              f"{'one config':>10} {'med%':>6} {'worst':>6} | err")
        for n in SIZES:
            r = race(n, inner)
            k, c = r["one kernel"], r["one config"]
            ok = k[3][1] and c[3][1]
            print(f"{n:>6} {r['cublas'][0]:7.1f} | {k[0]:10.1f} {k[1]:6.1f} {k[2]:6.1f} | "
                  f"{c[0]:10.1f} {c[1]:6.1f} {c[2]:6.1f} | "
                  f"{max(k[3][0], c[3][0]):.1e}{'' if ok else ' FAIL'}")


if __name__ == "__main__":
    main()
