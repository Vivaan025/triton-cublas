"""Fair head-to-head timing: every kernel takes turns, round after round,
so GPU drift (temperature, clock speed) hits all of them equally.

Run on the GPU box:  python compare.py
"""
import statistics
import torch
import triton

from bench import make_inputs, time_fn, tflops, check
from k2_dot import matmul2
from k3_grouped import matmul3

# Winner of sweep.py at N=4096.
BEST = dict(BM=64, BN=128, BK=32, num_warps=4, num_stages=3)


def interleaved(fns, n, rounds=10, runs=5):
    """fns: {name: function(a, b) -> c}. The first entry is the 100% baseline."""
    a, b = make_inputs(n)
    c_ref = torch.matmul(a, b)
    calls = {name: (lambda f=f: f(a, b)) for name, f in fns.items()}

    # First call of each: triggers compilation and checks the answer.
    errs = {name: check(call(), c_ref) for name, call in calls.items()}

    times = {name: [] for name in calls}
    for _ in range(rounds):
        for name, call in calls.items():
            times[name] += time_fn(call, warmup=1, runs=runs)

    base = statistics.median(next(iter(times.values())))
    print(f"\n== N={n}, interleaved ({rounds} rounds x {runs} runs) ==")
    for name, ts in times.items():
        med = statistics.median(ts)
        err, ok = errs[name]
        print(f"{name:<20} {tflops(n, med):6.1f} TFLOPS  "
              f"{100 * base / med:5.1f}%  err={err:.1e}{'' if ok else '  FAIL'}")


def main():
    print(f"torch {torch.__version__} | triton {triton.__version__} | "
          f"{torch.cuda.get_device_name(0)}")
    fns = {
        "cublas": torch.matmul,
        "k2 (2D grid)": lambda a, b: matmul2(a, b, **BEST),
    }
    for g in [1, 2, 4, 8, 16, 32]:
        fns[f"k3 GROUP_M={g}"] = lambda a, b, g=g: matmul3(a, b, GROUP_M=g, **BEST)

    for n in [4096, 8192]:
        interleaved(fns, n)


if __name__ == "__main__":
    main()
