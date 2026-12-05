import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel3(a_ptr, b_ptr, c_ptr, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GROUP_M: tl.constexpr):
    # 1D grid: one id per tile. We translate it into (tile row, tile column)
    # so that ids fill a band of GROUP_M rows at a time, going DOWN the band
    # first and then stepping across. Programs that run together then sit in
    # a compact block of C and share strips of both A and B in the L2 cache.
    pid = tl.program_id(0)                       # my id: 0, 1, 2, ...
    num_m = N // BM                              # tiles down
    num_n = N // BN                              # tiles across
    num_in_group = GROUP_M * num_n               # tiles in one band of rows
    group_id = pid // num_in_group               # which band am I in?
    first_m = group_id * GROUP_M                 # first row of that band
    group_size = min(num_m - first_m, GROUP_M)   # last band may be shorter
    pid_in_group = pid % num_in_group            # my position inside the band
    pid_m = first_m + pid_in_group % group_size  # go down the band first
    pid_n = pid_in_group // group_size           # then step across

    rows = pid_m * BM + tl.arange(0, BM)     # rows of C I own, shape (BM,)
    cols = pid_n * BN + tl.arange(0, BN)     # cols of C I own, shape (BN,)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, N, BK):
        ks = k0 + tl.arange(0, BK)           # this chunk's k indices, shape (BK,)

        # A[rows, ks] -> shape (BM, BK)
        a = tl.load(a_ptr + rows[:, None] * N + ks[None, :])

        # B[ks, cols] -> shape (BK, BN)
        b = tl.load(b_ptr + ks[:, None] * N + cols[None, :])

        # Tensor core: returns acc + a @ b, so assign it back to acc.
        acc = tl.dot(a, b, acc)

    # store acc into C[rows, cols]
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.float16))


def matmul3(a, b, BM=64, BN=128, BK=32, GROUP_M=8, **opts):
    # opts are compiler options passed straight to Triton, e.g.
    # num_warps=4, num_stages=3. Left empty, Triton uses its defaults.
    n = a.shape[0]
    assert n % BM == 0 and n % BN == 0 and n % BK == 0
    assert a.is_contiguous() and b.is_contiguous()
    c = torch.empty((n, n), device=a.device, dtype=torch.float16)
    grid = ((n // BM) * (n // BN),)          # one id per tile
    matmul_kernel3[grid](a, b, c, n, BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M, **opts)
    return c
