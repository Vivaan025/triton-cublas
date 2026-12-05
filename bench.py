import time
import statistics
import torch
import triton
from k0_naive import matmul0
from k1_naive import matmul1
from k2_dot import matmul2




def make_inputs(n, dtype=torch.float16, seed=0):
    # Same seed 
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(n, n, device="cuda", dtype=dtype, generator=g)
    b = torch.randn(n, n, device="cuda", dtype=dtype, generator=g)
    return a, b


def time_fn(fn, warmup=3, runs=20, inner=1):
    # inner = how many calls to queue back to back per measurement.
    # With inner=1 each measurement also contains the fixed cost of starting
    # a kernel from Python. With inner=10 the GPU is still busy with call 1
    # while Python queues calls 2..10, so that fixed cost is hidden and we
    # measure what the GPU itself can do. Returned times are per call.
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()          # GPU is idle before we start
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()                          # only queues the work
        torch.cuda.synchronize()          # wait until it has finished
        times.append((time.perf_counter() - t0) / inner)
    return times


def tflops(n, seconds):
    return 2 * n**3 / seconds / 1e12


def check(c, c_ref, rtol=1e-2):
    # Compare in fp32. 
    c, c_ref = c.float(), c_ref.float()
    err = ((c - c_ref).abs().max() / c_ref.abs().max()).item()
    return err, err < rtol


KERNELS = {
    "cublas": torch.matmul,
    "k0_naive": matmul0,
    "k1_naive": matmul1,
    "k2_dot": matmul2,
}


def main():
    print(f"torch {torch.__version__} | triton {triton.__version__} | "
          f"{torch.cuda.get_device_name(0)}")
    print(f"{'N':>6} {'kernel':>10} {'median TFLOPS':>14} {'min':>8} {'max':>8} {'rel err':>9}")
    for n in [1024, 2048, 4096]:
        a, b = make_inputs(n)
        c_ref = torch.matmul(a, b)
        for name, fn in KERNELS.items():
            times = time_fn(lambda: fn(a, b))
            err, ok = check(fn(a, b), c_ref)
            med = tflops(n, statistics.median(times))
            lo = tflops(n, max(times))
            hi = tflops(n, min(times))
            flag = "" if ok else "  FAIL"
            print(f"{n:>6} {name:>10} {med:>14.1f} {lo:>8.1f} {hi:>8.1f} {err:>9.1e}{flag}")

if __name__ == "__main__":
    main()