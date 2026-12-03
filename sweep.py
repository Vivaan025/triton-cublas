"""Step 4/5: try many (tile size, num_warps, num_stages) settings for Kernel 2.

Run on the GPU box:  python sweep.py
Takes a while: every setting is a fresh compile.
"""
import itertools
import statistics
import torch
import triton

from bench import make_inputs, time_fn, tflops, check
from k2_dot import matmul2

N = 4096

BMS = [64, 128, 256]
BNS = [64, 128, 256]
BKS = [16, 32, 64]
WARPS = [4, 8]
STAGES = [1, 2, 3, 4]


def label(cfg):
    BM, BN, BK, W, S = cfg
    return f"BM={BM:<3} BN={BN:<3} BK={BK:<2} warps={W} stages={S}"


def make_fn(a, b, cfg):
    BM, BN, BK, W, S = cfg
    return lambda: matmul2(a, b, BM=BM, BN=BN, BK=BK, num_warps=W, num_stages=S)


def main():
    print(f"torch {torch.__version__} | triton {triton.__version__} | "
          f"{torch.cuda.get_device_name(0)} | N={N}")
    a, b = make_inputs(N)
    cublas = lambda: torch.matmul(a, b)
    c_ref = cublas()

    def quick(fn):
        return tflops(N, statistics.median(time_fn(fn, warmup=2, runs=10)))

    print(f"cublas before sweep: {quick(cublas):.1f} TFLOPS")

    # ---- Pass 1: one quick measurement of every setting -------------------
    results = []                             # (tflops, cfg)
    for cfg in itertools.product(BMS, BNS, BKS, WARPS, STAGES):
        fn = make_fn(a, b, cfg)
        try:
            t = quick(fn)
            err, ok = check(fn(), c_ref)
        except Exception as e:               # e.g. tile does not fit
            print(f"{label(cfg)}   SKIP ({type(e).__name__})")
            continue
        print(f"{label(cfg)}   {t:6.1f} TFLOPS  err={err:.1e}{'' if ok else '  FAIL'}")
        if ok:
            results.append((t, cfg))

    print(f"cublas after sweep:  {quick(cublas):.1f} TFLOPS")

    results.sort(reverse=True)
    print("\n== Top 10 overall ==")
    for t, cfg in results[:10]:
        print(f"{label(cfg)}   {t:6.1f}")

    print("\n== Top 5 with stages=1 (no pipelining) ==")
    for t, cfg in [r for r in results if r[1][4] == 1][:5]:
        print(f"{label(cfg)}   {t:6.1f}")

    # ---- Pass 2: re-measure the leaders fairly ----------------------------
    # The GPU drifts over time (temperature, clock speed). So we take turns:
    # each round times cuBLAS and every finalist once, back to back. Drift
    # then hits all of them equally.
    finalists = {"cublas": cublas}
    for t, cfg in results[:5]:
        finalists[label(cfg)] = make_fn(a, b, cfg)
    times = {name: [] for name in finalists}
    for _ in range(10):
        for name, fn in finalists.items():
            times[name] += time_fn(fn, warmup=1, runs=5)

    base = statistics.median(times["cublas"])
    print("\n== Finalists, interleaved (10 rounds x 5 runs) ==")
    for name, ts in times.items():
        med = statistics.median(ts)
        print(f"{name:<42} {tflops(N, med):6.1f} TFLOPS   "
              f"{100 * base / med:5.1f}% of cublas")


if __name__ == "__main__":
    main()
