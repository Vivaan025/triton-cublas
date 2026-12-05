"""The numbers for the blog, from one script and one session.

Run on the GPU box:  python final.py 2>&1 | tee final.log

Part 1  the kernel ladder (k0 ... k5) against cuBLAS, at N=4096 and N=8192
Part 2  the tuned kernel against cuBLAS at every size, timed two ways,
        plus the power the GPU draws while running each of them

Run it more than once (different days, cold and warm GPU). A result that
shows up every time is one you can publish.
"""
import json
import os
import statistics
import subprocess
import threading
import time
import torch
import triton

from bench import make_inputs, check
from compare import interleaved
from tune import paired, make_fn, label
from k0_naive import matmul0
from k1_naive import matmul1
from k2_dot import matmul2
from k3_grouped import matmul3
from k4_micro import matmul4
from k5_order import matmul5

# Winners from tune.py: (BM, BN, BK, num_warps, num_stages, tile order)
CONFIGS = {
    512:   (32, 64, 32, 4, 4, "grouped:32"),
    1024:  (128, 64, 32, 8, 3, "grouped:8"),
    2048:  (64, 64, 64, 4, 3, "grouped:16"),
    4096:  (64, 128, 32, 4, 3, "hilbert"),
    8192:  (128, 128, 32, 4, 3, "grouped:32"),
    16384: (128, 128, 32, 4, 3, "grouped:16"),
}

TILE = dict(BM=64, BN=128, BK=32, num_warps=4)

LADDER = {
    "cublas": torch.matmul,
    "k0 no tensor core": matmul0,
    "k1 tf32 (compiler)": matmul1,
    "k2 tl.dot": lambda a, b: matmul2(a, b),
    "k2 tuned, 1 stage": lambda a, b: matmul2(a, b, num_stages=1, **TILE),
    "k2 tuned, 3 stages": lambda a, b: matmul2(a, b, num_stages=3, **TILE),
    "k3 grouped order": lambda a, b: matmul3(a, b, GROUP_M=64, num_stages=3, **TILE),
    "k4 const N": lambda a, b: matmul4(a, b, num_stages=3, **TILE),
    "k5 hilbert": lambda a, b: matmul5(a, b, order="hilbert", num_stages=3, **TILE),
}


def gpu_state():
    """(power in watts, temperature in C) right now, or None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout
        p, t = out.strip().splitlines()[0].split(",")
        return float(p), float(t)
    except Exception:
        return None


def power_during(fn, seconds=4.0):
    """Run fn in a loop for a few seconds while a helper thread reads the
    GPU's power draw. Returns (median watts, max temperature)."""
    samples, stop = [], threading.Event()

    def poll():
        while not stop.is_set():
            s = gpu_state()
            if s:
                samples.append(s)
            stop.wait(0.3)

    th = threading.Thread(target=poll)
    th.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn()
        torch.cuda.synchronize()
    stop.set()
    th.join()
    samples = samples[1:] or samples         # first reading may predate the load
    if not samples:
        return float("nan"), float("nan")
    return statistics.median(p for p, _ in samples), max(t for _, t in samples)


def main():
    header = (f"torch {torch.__version__} | triton {triton.__version__} | "
              f"{torch.cuda.get_device_name(0)}")
    print(header)
    print("GPU at start (W, C):", gpu_state())

    # ---- Part 1: the ladder ------------------------------------------------
    for n in [4096, 8192]:
        interleaved(LADDER, n, rounds=10, inner=10)

    # ---- Part 2: tuned kernel vs cuBLAS at every size ----------------------
    rows = []
    for n, cfg in CONFIGS.items():
        a, b = make_inputs(n)
        cublas = lambda: torch.matmul(a, b)
        fn = make_fn(a, b, cfg)
        err, ok = check(fn(), cublas())
        row = {"n": n, "config": label(cfg), "err": err, "ok": ok}
        for inner in (10, 1):
            cb, ours, med, worst, top = paired(cublas, fn, n, inner)
            row[f"inner{inner}"] = dict(cublas=cb, ours=ours, median=med,
                                        worst=worst, best=top)
        row["watts_cublas"], row["temp_cublas"] = power_during(cublas)
        row["watts_ours"], row["temp_ours"] = power_during(fn)
        rows.append(row)
        print(f"done N={n}")

    print("\n================ FINAL ================")
    print("b2b = 10 back-to-back calls per measurement, single = 1 call")
    print(f"{'N':>6} {'cublas':>7} {'ours':>7} {'b2b med%':>9} {'worst':>6} {'best':>6} "
          f"{'single med%':>12} {'worst':>6} {'W cublas':>9} {'W ours':>7} {'maxC':>5}  "
          f"err      config")
    for r in rows:
        t, s = r["inner10"], r["inner1"]
        print(f"{r['n']:>6} {t['cublas']:7.1f} {t['ours']:7.1f} {t['median']:9.1f} "
              f"{t['worst']:6.1f} {t['best']:6.1f} {s['median']:12.1f} {s['worst']:6.1f} "
              f"{r['watts_cublas']:9.0f} {r['watts_ours']:7.0f} "
              f"{max(r['temp_cublas'], r['temp_ours']):5.0f}  "
              f"{r['err']:.1e}{'' if r['ok'] else ' FAIL'}  {r['config']}")

    os.makedirs("results", exist_ok=True)
    path = time.strftime("results/final_%Y%m%d_%H%M%S.json")
    with open(path, "w") as f:
        json.dump({"env": header, "rows": rows}, f, indent=2)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
