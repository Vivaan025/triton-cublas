import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel2(a_ptr, b_ptr, c_ptr, N,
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

        # Tensor core: returns acc + a @ b, so assign it back to acc.
        acc = tl.dot(a, b, acc)

    # store acc into C[rows, cols]
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.float16))


def matmul2(a, b, BM=64, BN=64, BK=32, **opts):
    # opts are compiler options passed straight to Triton, e.g.
    # num_warps=8, num_stages=3. Left empty, Triton uses its defaults.
    n = a.shape[0]
    assert n % BM == 0 and n % BN == 0 and n % BK == 0
    assert a.is_contiguous() and b.is_contiguous()
    c = torch.empty((n, n), device=a.device, dtype=torch.float16)
    grid = (n // BM, n // BN)                            # 3: (tiles down, tiles across)
    matmul_kernel2[grid](a, b, c, n, BM=BM, BN=BN, BK=BK, **opts)
    return c