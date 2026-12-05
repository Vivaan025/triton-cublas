import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel4(a_ptr, b_ptr, c_ptr,
                   N: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GROUP_M: tl.constexpr, STORE_MOD: tl.constexpr):
    # Kernel 3 plus two small changes:
    #  1. N is now a compile-time constant (tl.constexpr). The compiler knows
    #     the matrix width and the loop length while it builds the kernel,
    #     so it can simplify the address arithmetic. Cost: one compile per N.
    #  2. STORE_MOD is a cache hint for the final write of C (see matmul4).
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
        a = tl.load(a_ptr + rows[:, None] * N + ks[None, :])   # (BM, BK)
        b = tl.load(b_ptr + ks[:, None] * N + cols[None, :])   # (BK, BN)
        acc = tl.dot(a, b, acc)              # tensor core: acc + a @ b

    # C is written once and never read back by this kernel. A cache hint
    # tells the GPU not to spend L2 shelf space on it, leaving more room
    # for A and B.
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.float16),
             cache_modifier=STORE_MOD)


def matmul4(a, b, BM=64, BN=128, BK=32, GROUP_M=64, STORE_MOD="", **opts):
    # STORE_MOD: ""    = default write
    #            ".wt" = write-through: send straight to memory
    #            ".cs" = cache-streaming: data that will not be reused soon
    # opts are compiler options passed straight to Triton (num_warps, ...).
    n = a.shape[0]
    assert n % BM == 0 and n % BN == 0 and n % BK == 0
    assert a.is_contiguous() and b.is_contiguous()
    c = torch.empty((n, n), device=a.device, dtype=torch.float16)
    grid = ((n // BM) * (n // BN),)          # one id per tile
    matmul_kernel4[grid](a, b, c, N=n, BM=BM, BN=BN, BK=BK,
                         GROUP_M=GROUP_M, STORE_MOD=STORE_MOD, **opts)
    return c
