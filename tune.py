"""Step 9: find the best Kernel 5 settings for each matrix size, then race the
winner against cuBLAS.

Run on the GPU box:
    python tune.py                 # all sizes (long: every setting compiles)
    python tune.py 4096 8192       # only these sizes

For each N:
  Phase 1  try every tile size / warps / stages, with the Hilbert order
  Phase 2  take the 3 best and try every tile order on them
  Phase 3  race the winner against cuBLAS in paired rounds, timed two ways
"""
import itertools
import json
import os
import statistics
import sys
import torch
import triton

from bench import make_inputs, time_fn, tflops, check
from k5_order import matmul5

SIZES = [512, 1024, 2048, 4096, 8192, 16384]

BMS = [32, 64, 128]
BNS = [32, 64, 128]
BKS = [16, 32, 64]
WARPS = [4, 8]
STAGES = [3, 4]
ORDERS = ["hilbert"] + [f"grouped:{g}" for g in [4, 8, 16, 32, 64, 128]]


def label(cfg):
    BM, BN, BK, W, S, order = cfg
    return f"BM={BM:<3} BN={BN:<3} BK={BK:<2} warps={W} stages={S} {order}"


def make_fn(a, b, cfg):
    BM, BN, BK, W, S, order = cfg
    return lambda: matmul5(a, b, BM=BM, BN=BN, BK=BK, order=order,
                           num_warps=W, num_stages=S)


def quick(fn, n):
    # One fast measurement, back-to-back calls. Fewer calls for the huge size.
    inner = 3 if n >= 16384 else 10
    return tflops(n, statistics.median(time_fn(fn, warmup=2, runs=5, inner=inner)))


def try_cfgs(a, b, n, cfgs):
    """Quick-time each setting. Returns [(tflops, cfg)] best first."""
    out = []
    for cfg in cfgs:
        try:
            out.append((quick(make_fn(a, b, cfg), n), cfg))
        except Exception as e:               # setting does not compile / fit
            print(f"   skip {label(cfg)} ({type(e).__name__})")
    out.sort(reverse=True)
    return out


def paired(base_fn, fn, n, inner, rounds=20, runs=5):
    """Race fn against base_fn in alternating rounds.
    Returns (base TFLOPS, fn TFLOPS, median %, worst %, best %)."""
    tb, tf = [], []
    for _ in range(rounds):
        tb.append(statistics.median(time_fn(base_fn, warmup=1, runs=runs, inner=inner)))
        tf.append(statistics.median(time_fn(fn, warmup=1, runs=runs, inner=inner)))
    pct = [100 * x / y for x, y in zip(tb, tf)]
    return (tflops(n, statistics.median(tb)), tflops(n, statistics.median(tf)),
            statistics.median(pct), min(pct), max(pct))


def tune(n):
    print(f"\n########## N={n} ##########")
    a, b = make_inputs(n)
    cublas = lambda: torch.matmul(a, b)
    c_ref = cublas()

    # Phase 1: tile size, warps, stages (tile must not be larger than the matrix)
    cfgs = [(BM, BN, BK, W, S, "hilbert")
            for BM, BN, BK, W, S in itertools.product(BMS, BNS, BKS, WARPS, STAGES)
            if BM <= n and BN <= n]
    p1 = try_cfgs(a, b, n, cfgs)
    print("Phase 1 top 5 (Hilbert order):")
    for t, cfg in p1[:5]:
        print(f"   {label(cfg)}   {t:6.1f}")

    # Phase 2: every tile order on the 3 best
    cfgs = [cfg[:5] + (order,) for _, cfg in p1[:3] for order in ORDERS]
    p2 = try_cfgs(a, b, n, cfgs)
    print("Phase 2 top 5 (all orders):")
    for t, cfg in p2[:5]:
        print(f"   {label(cfg)}   {t:6.1f}")

    # Winner = fastest setting that also gives the right answer
    for _, best in p2:
        err, ok = check(make_fn(a, b, best)(), c_ref)
        if ok:
            break
    fn = make_fn(a, b, best)

    # Phase 3: the real measurement, two ways
    row = {"n": n, "config": label(best), "err": err}
    for inner in (10, 1):
        cb, ours, med, worst, top = paired(cublas, fn, n, inner)
        row[f"inner{inner}"] = dict(cublas=cb, ours=ours, median=med, worst=worst, best=top)
        print(f"Phase 3, {inner:>2} call(s) per measurement: cublas {cb:6.1f}  ours {ours:6.1f}  "
              f"median {med:5.1f}%  worst {worst:5.1f}%  best {top:5.1f}%")
    return row


def main():
    sizes = [int(s) for s in sys.argv[1:]] or SIZES
    print(f"torch {torch.__version__} | triton {triton.__version__} | "
          f"{torch.cuda.get_device_name(0)}")
    rows = [tune(n) for n in sizes]

    print("\n================ FINAL ================")
    print("b2b = 10 back-to-back calls per measurement, single = 1 call")
    print(f"{'N':>6} {'cublas':>7} {'ours':>7} {'b2b med%':>9} {'worst':>6} {'best':>6} "
          f"{'single med%':>12}  config")
    for r in rows:
        t, s = r["inner10"], r["inner1"]
        print(f"{r['n']:>6} {t['cublas']:7.1f} {t['ours']:7.1f} {t['median']:9.1f} "
              f"{t['worst']:6.1f} {t['best']:6.1f} {s['median']:12.1f}  {r['config']}")

    os.makedirs("results", exist_ok=True)
    path = f"results/tune_{'_'.join(str(n) for n in sizes)}.json"
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
