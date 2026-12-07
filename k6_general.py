import torch
import triton
import triton.language as tl

from k5_order import _order_table


@triton.jit
def matmul_kernel6(a_ptr, b_ptr, c_ptr, order_ptr, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Kernel 5 with ONE difference: N is an ordinary run-time argument again.
    # So this kernel is compiled once and then works for any matrix size
    # (that the tile sizes divide), the way a library kernel has to.
    pid = tl.program_id(0)
    pid_m = tl.load(order_ptr + 2 * pid)         # table[pid][0]
    pid_n = tl.load(order_ptr + 2 * pid + 1)     # table[pid][1]

    rows = pid_m * BM + tl.arange(0, BM)     # rows of C I own, shape (BM,)
    cols = pid_n * BN + tl.arange(0, BN)     # cols of C I own, shape (BN,)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, N, BK):
        ks = k0 + tl.arange(0, BK)           # this chunk's k indices, shape (BK,)
        a = tl.load(a_ptr + rows[:, None] * N + ks[None, :])   # (BM, BK)
        b = tl.load(b_ptr + ks[:, None] * N + cols[None, :])   # (BK, BN)
        acc = tl.dot(a, b, acc)              # tensor core: acc + a @ b

    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.float16))


def matmul6(a, b, BM=64, BN=128, BK=32, order="hilbert", **opts):
    n = a.shape[0]
    assert n % BM == 0 and n % BN == 0 and n % BK == 0
    assert a.is_contiguous() and b.is_contiguous()
    num_m, num_n = n // BM, n // BN
    table = _order_table(order, num_m, num_n, a.device)
    c = torch.empty((n, n), device=a.device, dtype=torch.float16)
    matmul_kernel6[(num_m * num_n,)](a, b, c, table, n, BM=BM, BN=BN, BK=BK, **opts)
    return c
