import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel5(a_ptr, b_ptr, c_ptr, order_ptr,
                   N: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Kernel 4, but the tile order is no longer a formula inside the kernel.
    # It is a lookup table built in Python: entry `pid` holds the
    # (tile row, tile column) that program `pid` should compute. Any order we
    # can write down in Python (grouped, Hilbert, ...) works with this kernel.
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


# ---------------------------------------------------------------------------
# Tile orders. Each returns a list of (tile_row, tile_col), one per tile, in
# the order the programs should run.
# ---------------------------------------------------------------------------

def grouped_order(num_m, num_n, group_m=64):
    """Same order as Kernel 3/4: bands of group_m rows, down first, then across."""
    order = []
    for first_m in range(0, num_m, group_m):
        size = min(group_m, num_m - first_m)
        for n in range(num_n):
            for m in range(first_m, first_m + size):
                order.append((m, n))
    return order


def _hilbert_d2xy(side, d):
    """Position number d along a Hilbert curve -> (x, y) on a side x side grid."""
    x = y = 0
    s = 1
    while s < side:
        rx = 1 & (d // 2)
        ry = 1 & (d ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        d //= 4
        s *= 2
    return x, y


def hilbert_order(num_m, num_n):
    """Hilbert curve over the tile grid.

    A Hilbert curve needs a square grid. Ours is not square (with 64x128
    tiles there are twice as many tile rows as tile columns), so we glue
    neighbouring tiles into square "cells" and run the curve over the cells.
    """
    r_m = max(1, num_m // num_n)             # tiles per cell, vertically
    r_n = max(1, num_n // num_m)             # tiles per cell, horizontally
    side = num_m // r_m
    assert side == num_n // r_n and side & (side - 1) == 0, \
        "tile grid must reduce to a power-of-two square"
    order = []
    for d in range(side * side):
        x, y = _hilbert_d2xy(side, d)
        for i in range(r_m):
            for j in range(r_n):
                order.append((y * r_m + i, x * r_n + j))
    return order


def _build_order(kind, num_m, num_n):
    # kind: "hilbert", "grouped" (band of 64 rows) or "grouped:G" (band of G rows)
    if kind == "hilbert":
        return hilbert_order(num_m, num_n)
    if kind.startswith("grouped"):
        group_m = int(kind.split(":")[1]) if ":" in kind else 64
        return grouped_order(num_m, num_n, group_m)
    raise ValueError(f"unknown tile order: {kind}")


_table_cache = {}                            # build each table only once


def _order_table(kind, num_m, num_n, device):
    key = (kind, num_m, num_n, str(device))
    if key not in _table_cache:
        order = _build_order(kind, num_m, num_n)
        assert sorted(order) == [(m, n) for m in range(num_m) for n in range(num_n)], \
            "every tile must appear exactly once"
        _table_cache[key] = torch.tensor(order, dtype=torch.int32, device=device).contiguous()
    return _table_cache[key]


def matmul5(a, b, BM=64, BN=128, BK=32, order="hilbert", **opts):
    n = a.shape[0]
    assert n % BM == 0 and n % BN == 0 and n % BK == 0
    assert a.is_contiguous() and b.is_contiguous()
    num_m, num_n = n // BM, n // BN
    table = _order_table(order, num_m, num_n, a.device)
    c = torch.empty((n, n), device=a.device, dtype=torch.float16)
    matmul_kernel5[(num_m * num_n,)](a, b, c, table, N=n, BM=BM, BN=BN, BK=BK, **opts)
    return c
