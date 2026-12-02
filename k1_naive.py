import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel1(a_ptr, b_ptr, c_ptr, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)                 # which tile row am I?
    pid_n = tl.program_id(1)                 # which tile column am I?
    rows = pid_m * BM + tl.arange(0, BM)     # rows of C I own, shape (BM,)
    cols = pid_n * BN + tl.arange(0, BN)     # cols of C I own, shape (BN,)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, N, BK):
        ks = k0 + tl.arange(0, BK)           # this chunk's k indices, shape (BK,)

        # A[rows, ks] -> shape (BM, BK)
        a = tl.load(a_ptr + rows[:, None] * N + ks[None, :])

        #B[ks, cols] -> shape (BK, BN)
        b = tl.load(b_ptr + ks[:, None] * N + cols[None, :])

        a = a.to(tl.float32)
        b = b.to(tl.float32)
        prod = a[:, :, None] * b[None, :, :]   # shape (BM, BK, BN)
        acc += tl.sum(prod, axis=1)            # sum over k -> (BM, BN)

    # store acc into C[rows, cols]
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.float16))


def matmul1(a, b, BM=32, BN=32, BK=8):
    n = a.shape[0]
    assert n % BM == 0 and n % BN == 0 and n % BK == 0
    assert a.is_contiguous() and b.is_contiguous()
    c = torch.empty((n, n), device=a.device, dtype=torch.float16)
    grid = (n // BM, n // BN)                            # 3: (tiles down, tiles across)
    matmul_kernel1[grid](a, b, c, n, BM=BM, BN=BN, BK=BK)
    return c