import time
import statistics
import torch
import triton


def make_inputs(n, dtype=torch.float16, seed=0):
    # Same seed 
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(n, n, device="cuda", dtype=dtype, generator=g)
    b = torch.randn(n, n, device="cuda", dtype=dtype, generator=g)
    return a, b


def time_fn(fn, warmup=3, runs=20):
    # Warmup
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()          # GPU is idle before we start
        t0 = time.perf_counter()
        fn()                              # only queues the work
        torch.cuda.synchronize()          # wait until it has finished
        times.append(time.perf_counter() - t0)
    return times


def tflops(n, seconds):
    return 2 * n**3 / seconds / 1e12


def check(c, c_ref, rtol=1e-2):
    # Compare in fp32. 
    c, c_ref = c.float(), c_ref.float()
    err = ((c - c_ref).abs().max() / c_ref.abs().max()).item()
    return err, err < rtol


def main():
    print(f"torch {torch.__version__} | triton {triton.__version__} | "
          f"{torch.cuda.get_device_name(0)}")
    print(f"{'N':>6} {'median TFLOPS':>14} {'min':>8} {'max':>8}")
    for n in [512, 1024, 2048, 4096, 8192]:
        a, b = make_inputs(n)
        times = time_fn(lambda: torch.matmul(a, b))
        med = tflops(n, statistics.median(times))
        lo = tflops(n, max(times))        # slowest run = lowest TFLOPS
        hi = tflops(n, min(times))
        print(f"{n:>6} {med:>14.1f} {lo:>8.1f} {hi:>8.1f}")


if __name__ == "__main__":
    main()