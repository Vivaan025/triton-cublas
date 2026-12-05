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


def interleaved(fns, n, rounds=20, runs=5, inner=1):
    """fns: {name: function(a, b) -> c}. The first entry is the 100% baseline."""
    a, b = make_inputs(n)
    c_ref = torch.matmul(a, b)
    calls = {name: (lambda f=f: f(a, b)) for name, f in fns.items()}

    # First call of each: triggers compilation and checks the answer.
    errs = {name: check(call(), c_ref) for name, call in calls.items()}

    # per_round[name] = one median time per round
    per_round = {name: [] for name in calls}
    for _ in range(rounds):
        for name, call in calls.items():
            per_round[name].append(
                statistics.median(time_fn(call, warmup=1, runs=runs, inner=inner)))

    # Compare each kernel with the baseline measured in the SAME round, then
    # look at how that percentage varies from round to round. If even the
    # worst round is above 100%, the win is real and not luck.
    base = next(iter(per_round.values()))
    print(f"\n== N={n}, interleaved ({rounds} rounds x {runs} runs, "
          f"{inner} call(s) per measurement) ==")
    print(f"{'kernel':<20} {'TFLOPS':>7}  {'% of baseline: median':>22} "
          f"{'worst':>7} {'best':>7}  err")
    for name, ts in per_round.items():
        pct = [100 * b / t for b, t in zip(base, ts)]
        err, ok = errs[name]
        print(f"{name:<20} {tflops(n, statistics.median(ts)):7.1f}  "
              f"{statistics.median(pct):22.1f} {min(pct):7.1f} {max(pct):7.1f}  "
              f"{err:.1e}{'' if ok else '  FAIL'}")


def main():
    print(f"torch {torch.__version__} | triton {triton.__version__} | "
          f"{torch.cuda.get_device_name(0)}")
    fns = {
        "cublas": torch.matmul,
        "k2 (2D grid)": lambda a, b: matmul2(a, b, **BEST),
    }
    for g in [32, 64]:
        fns[f"k3 GROUP_M={g}"] = lambda a, b, g=g: matmul3(a, b, GROUP_M=g, **BEST)

    # Each size twice: one call per measurement, then ten back to back.
    for n in [4096, 8192]:
        for inner in [1, 10]:
            interleaved(fns, n, rounds=20, inner=inner)


if __name__ == "__main__":
    main()
