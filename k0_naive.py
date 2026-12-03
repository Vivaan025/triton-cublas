import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel0(a_ptr, b_ptr, c_ptr, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # BK is unused here; it is accepted only so inspect_ptx.dump can call
    # every kernel the same way.
    pid_m = tl.program_id(0)                 # which tile row am I?
    pid_n = tl.program_id(1)                 # which tile column am I?
    rows = pid_m * BM + tl.arange(0, BM)     # rows of C I own, shape (BM,)
    cols = pid_n * BN + tl.arange(0, BN)     # cols of C I own, shape (BN,)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    # One k at a time: no "sum over k" for the compiler to turn into a
    # tensor-core instruction.
    for k in range(0, N):
        # A[rows, k] -> shape (BM,): one element from each of my rows
        a = tl.load(a_ptr + rows * N + k)

        # B[k, cols] -> shape (BN,): neighbours within row k
        b = tl.load(b_ptr + k * N + cols)

        a = a.to(tl.float32)
        b = b.to(tl.float32)
        acc += a[:, None] * b[None, :]       # outer product, shape (BM, BN)

    # store acc into C[rows, cols]
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.float16))


def matmul0(a, b, BM=32, BN=32):
    n = a.shape[0]
    assert n % BM == 0 and n % BN == 0
    assert a.is_contiguous() and b.is_contiguous()
    c = torch.empty((n, n), device=a.device, dtype=torch.float16)
    grid = (n // BM, n // BN)                # (tiles down, tiles across)
    matmul_kernel0[grid](a, b, c, n, BM=BM, BN=BN, BK=1)
    return c
