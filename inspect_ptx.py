import torch
from k0_naive import matmul_kernel0
from k1_naive import matmul_kernel1
from k2_dot import matmul_kernel2


def dump(kernel, name, BM, BN, BK, n=1024):
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    c = torch.empty_like(a)
    compiled = kernel[(n // BM, n // BN)](a, b, c, n, BM=BM, BN=BN, BK=BK)
    ptx = compiled.asm["ptx"]
    with open(f"{name}.ptx", "w") as f:
        f.write(ptx)
    print(name, {op: ptx.count(op) for op in ["mma", "fma", "mul.f32", "add.f32"]})
    for line in ptx.splitlines():
        if "mma" in line:
            print("   first mma line:", line.strip())
            break


dump(matmul_kernel0, "k0", 32, 32, 1)
dump(matmul_kernel1, "k1", 32, 32, 8)
dump(matmul_kernel2, "k2", 64, 64, 32)