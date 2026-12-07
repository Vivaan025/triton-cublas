# Results by stage

Every benchmark output, in the order it was produced on the RTX 5090
(torch 2.11.0+cu130, triton 3.6.0). The `pynvml` warning line is left out.
Numbers are TFLOPS unless marked as percent.

Numbers from different stages were measured at different times and the GPU
drifts between runs, so compare numbers within one table, not across tables.

---

## Step 1: cuBLAS baseline (`bench.py`)

```
     N  median TFLOPS      min      max
   512           20.7     15.3     21.3
  1024           97.2     93.5     98.6
  2048          162.8    161.9    163.5
  4096          216.5    215.4    217.2
  8192          225.3    220.9    227.7
```

## Step 2: Kernel 1 (`bench.py`)

First attempt failed with `TypeError: object of type 'ellipsis' has no len()`
because `grid = ...` had not been filled in. After the fix:

```
     N     kernel  median TFLOPS      min      max   rel err
  1024     cublas           96.0     82.3     97.3   0.0e+00
  1024   k1_naive           43.8     40.5     44.7   3.9e-04
  2048     cublas          162.3    160.8    163.3   0.0e+00
  2048   k1_naive           60.5     59.7     61.0   4.6e-04
  4096     cublas          216.6    216.1    217.2   0.0e+00
  4096   k1_naive           65.1     64.9     65.7   7.2e-04
```

## Step 3: Kernel 2 and the PTX (`inspect_ptx.py`, `bench.py`)

```
k1 {'mma': 2, 'fma': 0, 'mul.f32': 0, 'add.f32': 0}
   first mma line: mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 { %r98, %r99, %r100, %r101 }, { %r53, %r54, %r55, %r56 }, { %r51, %r52 }, { %r98, %r99, %r100, %r101 };
k2 {'mma': 16, 'fma': 0, 'mul.f32': 0, 'add.f32': 0}
   first mma line: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 { %r168, %r169, %r170, %r171 }, { %r71, %r72, %r73, %r74 }, { %r75, %r76 }, { %r168, %r169, %r170, %r171 };
```

```
     N     kernel  median TFLOPS      min      max   rel err
  1024     cublas           97.9     86.0     99.8   0.0e+00
  1024   k1_naive           44.1     39.8     45.3   3.9e-04
  1024     k2_dot           83.0     73.3     84.9   0.0e+00
  2048     cublas          162.9    161.7    163.5   0.0e+00
  2048   k1_naive           60.8     60.0     61.6   4.6e-04
  2048     k2_dot          156.6    155.2    157.2   0.0e+00
  4096     cublas          216.2    215.2    216.6   0.0e+00
  4096   k1_naive           64.9     64.4     65.3   7.2e-04
  4096     k2_dot          205.4    204.5    205.9   0.0e+00
```

## Step 3b: Kernel 0 (`inspect_ptx.py`, `bench.py`)

```
k0 {'mma': 0, 'fma': 4, 'mul.f32': 0, 'add.f32': 0}
k1 {'mma': 2, 'fma': 0, 'mul.f32': 0, 'add.f32': 0}
k2 {'mma': 16, 'fma': 0, 'mul.f32': 0, 'add.f32': 0}
```

```
     N     kernel  median TFLOPS      min      max   rel err
  1024     cublas           97.9     87.4     98.9   0.0e+00
  1024   k0_naive            9.8      9.5     10.0   7.8e-04
  1024   k1_naive           44.0     39.9     44.6   3.9e-04
  1024     k2_dot           83.3     74.8     85.2   0.0e+00
  2048     cublas          162.5    161.5    163.2   0.0e+00
  2048   k0_naive           11.7     11.7     11.8   4.6e-04
  2048   k1_naive           60.6     59.6     60.9   4.6e-04
  2048     k2_dot          155.7    153.5    157.5   0.0e+00
  4096     cublas          215.3    214.3    215.7   0.0e+00
  4096   k0_naive           11.9     11.9     12.3   7.2e-04
  4096   k1_naive           62.3     62.0     62.6   7.2e-04
  4096     k2_dot          196.0    195.3    199.6   0.0e+00
```

Note: `k2_dot` at N=4096 read 205.4 in the previous run and 196.0 here, with the same code.

## Steps 4 and 5: sweep of Kernel 2 at N=4096 (`sweep.py`)

Only the last three tables were pasted (the per-setting lines and any SKIP lines were not).

```
== Top 10 overall ==
BM=64  BN=128 BK=32 warps=4 stages=3    214.1
BM=128 BN=64  BK=32 warps=4 stages=3    213.5
BM=128 BN=64  BK=32 warps=4 stages=4    212.7
BM=64  BN=128 BK=32 warps=4 stages=4    212.3
BM=64  BN=128 BK=64 warps=4 stages=3    212.2
BM=64  BN=128 BK=64 warps=8 stages=3    211.7
BM=128 BN=64  BK=64 warps=4 stages=3    211.6
BM=64  BN=128 BK=32 warps=4 stages=2    211.4
BM=64  BN=64  BK=64 warps=4 stages=3    210.9
BM=128 BN=64  BK=64 warps=8 stages=3    210.8

== Top 5 with stages=1 (no pipelining) ==
BM=64  BN=128 BK=32 warps=4 stages=1    205.0
BM=128 BN=64  BK=64 warps=4 stages=1    204.9
BM=64  BN=128 BK=16 warps=4 stages=1    202.8
BM=128 BN=64  BK=32 warps=4 stages=1    202.1
BM=64  BN=128 BK=64 warps=4 stages=1    200.0

== Finalists, interleaved (10 rounds x 5 runs) ==
cublas                                      212.0 TFLOPS   100.0% of cublas
BM=64  BN=128 BK=32 warps=4 stages=3        209.9 TFLOPS    99.0% of cublas
BM=128 BN=64  BK=32 warps=4 stages=3        209.0 TFLOPS    98.6% of cublas
BM=128 BN=64  BK=32 warps=4 stages=4        208.3 TFLOPS    98.2% of cublas
BM=64  BN=128 BK=32 warps=4 stages=4        208.0 TFLOPS    98.1% of cublas
BM=64  BN=128 BK=64 warps=4 stages=3        207.6 TFLOPS    97.9% of cublas
```

## Step 6: Kernel 3, grouped order (`compare.py`), first run

Tile 64x128, BK=32, 4 warps, 3 stages for k2 and k3.

```
== N=4096, interleaved (10 rounds x 5 runs) ==
cublas                212.8 TFLOPS  100.0%  err=0.0e+00
k2 (2D grid)          211.0 TFLOPS   99.1%  err=0.0e+00
k3 GROUP_M=1          210.1 TFLOPS   98.7%  err=0.0e+00
k3 GROUP_M=2          210.4 TFLOPS   98.9%  err=0.0e+00
k3 GROUP_M=4          210.6 TFLOPS   99.0%  err=0.0e+00
k3 GROUP_M=8          210.5 TFLOPS   98.9%  err=0.0e+00
k3 GROUP_M=16         209.9 TFLOPS   98.6%  err=0.0e+00
k3 GROUP_M=32         210.3 TFLOPS   98.8%  err=0.0e+00

== N=8192, interleaved (10 rounds x 5 runs) ==
cublas                214.4 TFLOPS  100.0%  err=0.0e+00
k2 (2D grid)          200.8 TFLOPS   93.7%  err=0.0e+00
k3 GROUP_M=1          199.3 TFLOPS   93.0%  err=0.0e+00
k3 GROUP_M=2          199.5 TFLOPS   93.0%  err=0.0e+00
k3 GROUP_M=4          205.9 TFLOPS   96.0%  err=0.0e+00
k3 GROUP_M=8          211.4 TFLOPS   98.6%  err=0.0e+00
k3 GROUP_M=16         214.5 TFLOPS  100.1%  err=0.0e+00
k3 GROUP_M=32         216.4 TFLOPS  100.9%  err=0.0e+00
```

## Step 6b: larger GROUP_M, per-round percentages (`compare.py`)

```
== N=4096, interleaved (20 rounds x 5 runs) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 210.1                   100.0   100.0   100.0  0.0e+00
k2 (2D grid)           207.5                    98.9    98.7    99.2  0.0e+00
k3 GROUP_M=1           207.1                    98.6    98.0    98.9  0.0e+00
k3 GROUP_M=8           207.2                    98.7    98.2    99.0  0.0e+00
k3 GROUP_M=16          207.4                    98.8    98.3    99.1  0.0e+00
k3 GROUP_M=32          207.8                    98.9    98.5    99.3  0.0e+00
k3 GROUP_M=64          207.7                    98.9    98.4    99.1  0.0e+00
k3 GROUP_M=128         207.4                    98.9    98.4    99.2  0.0e+00

== N=8192, interleaved (20 rounds x 5 runs) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 211.7                   100.0   100.0   100.0  0.0e+00
k2 (2D grid)           200.0                    94.5    93.9    95.3  0.0e+00
k3 GROUP_M=1           198.7                    93.8    92.0    95.1  0.0e+00
k3 GROUP_M=8           208.1                    98.4    94.8    99.3  0.0e+00
k3 GROUP_M=16          213.8                   101.0    97.4   102.0  0.0e+00
k3 GROUP_M=32          215.9                   102.1    98.6   103.0  0.0e+00
k3 GROUP_M=64          217.2                   102.7    99.4   103.6  0.0e+00
k3 GROUP_M=128         200.2                    94.6    91.5    95.5  0.0e+00
```

## Step 7: single call vs ten back-to-back calls (`compare.py`)

```
== N=4096, interleaved (20 rounds x 5 runs, 1 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 212.6                   100.0   100.0   100.0  0.0e+00
k2 (2D grid)           210.8                    98.8    98.5    99.2  0.0e+00
k3 GROUP_M=32          210.6                    98.9    98.6    99.2  0.0e+00
k3 GROUP_M=64          210.5                    98.9    98.3    99.2  0.0e+00

== N=4096, interleaved (20 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 208.7                   100.0   100.0   100.0  0.0e+00
k2 (2D grid)           208.0                    99.6    99.2    99.7  0.0e+00
k3 GROUP_M=32          208.2                    99.7    99.1    99.8  0.0e+00
k3 GROUP_M=64          208.0                    99.6    98.7    99.7  0.0e+00

== N=8192, interleaved (20 rounds x 5 runs, 1 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 213.7                   100.0   100.0   100.0  0.0e+00
k2 (2D grid)           200.2                    93.7    93.4    94.0  0.0e+00
k3 GROUP_M=32          213.7                    99.9    99.4   100.7  0.0e+00
k3 GROUP_M=64          216.8                   101.4   100.7   101.6  0.0e+00

== N=8192, interleaved (20 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 212.6                   100.0   100.0   100.0  0.0e+00
k2 (2D grid)           195.8                    92.1    91.9    92.2  0.0e+00
k3 GROUP_M=32          214.9                   101.1   100.8   101.2  0.0e+00
k3 GROUP_M=64          215.9                   101.6   101.3   101.6  0.0e+00
```

## Step 7b: Kernel 4, micro-optimizations (`compare.py`)

```
== N=4096, interleaved (20 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 207.6                   100.0   100.0   100.0  0.0e+00
k3                     207.0                    99.7    99.0    99.8  0.0e+00
k4 const N             210.2                   101.3    99.7   101.4  0.0e+00
k4 const N + .wt       210.3                   101.3    99.2   101.4  0.0e+00
k4 const N + .cs       210.3                   101.3    98.4   101.4  0.0e+00

== N=8192, interleaved (20 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 212.0                   100.0   100.0   100.0  0.0e+00
k3                     215.5                   101.6    99.6   101.7  0.0e+00
k4 const N             218.8                   103.2   100.9   103.3  0.0e+00
k4 const N + .wt       218.8                   103.2   100.9   103.3  0.0e+00
k4 const N + .cs       218.7                   103.2   100.9   103.3  0.0e+00
```

## Step 8: Kernel 5, Hilbert order (`compare.py`)

```
== N=4096, interleaved (20 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 207.2                   100.0   100.0   100.0  0.0e+00
k4 (grouped)           209.8                   101.2   100.4   101.3  0.0e+00
k5 grouped table       209.8                   101.2    99.7   101.3  0.0e+00
k5 hilbert             210.0                   101.3    99.6   101.4  0.0e+00

== N=8192, interleaved (20 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 211.6                   100.0   100.0   100.0  0.0e+00
k4 (grouped)           218.5                   103.2   101.4   103.3  0.0e+00
k5 grouped table       218.5                   103.2   101.2   103.3  0.0e+00
k5 hilbert             216.7                   102.4   100.5   102.5  0.0e+00

== N=16384, interleaved (20 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 212.8                   100.0   100.0   100.0  0.0e+00
k4 (grouped)           204.0                    95.9    95.7    96.7  0.0e+00
k5 grouped table       204.1                    95.9    95.8    96.6  0.0e+00
k5 hilbert             214.1                   100.6   100.3   100.7  0.0e+00
```

## Step 9: per-size tuning (`tune.py`)

```
########## N=512 ##########
Phase 1 top 5 (Hilbert order):
   BM=32  BN=64  BK=32 warps=4 stages=3 hilbert     28.5
   BM=32  BN=64  BK=32 warps=4 stages=4 hilbert     28.5
   BM=64  BN=32  BK=32 warps=4 stages=4 hilbert     28.4
   BM=32  BN=64  BK=64 warps=8 stages=4 hilbert     28.2
   BM=32  BN=128 BK=16 warps=4 stages=4 hilbert     28.1
Phase 2 top 5 (all orders):
   BM=32  BN=64  BK=32 warps=4 stages=4 grouped:32     30.2
   BM=64  BN=32  BK=32 warps=4 stages=4 grouped:16     30.1
   BM=64  BN=32  BK=32 warps=4 stages=4 grouped:128     30.0
   BM=64  BN=32  BK=32 warps=4 stages=4 hilbert     30.0
   BM=32  BN=64  BK=32 warps=4 stages=4 grouped:64     29.9
Phase 3, 10 call(s) per measurement: cublas   47.2  ours   28.2  median  60.1%  worst  58.8%  best  63.0%
Phase 3,  1 call(s) per measurement: cublas   20.8  ours   17.7  median  84.7%  worst  82.4%  best  87.0%

########## N=1024 ##########
Phase 1 top 5 (Hilbert order):
   BM=128 BN=64  BK=32 warps=8 stages=4 hilbert    142.2
   BM=128 BN=64  BK=32 warps=8 stages=3 hilbert    142.0
   BM=64  BN=64  BK=32 warps=4 stages=3 hilbert    141.8
   BM=64  BN=64  BK=32 warps=4 stages=4 hilbert    141.7
   BM=128 BN=64  BK=64 warps=8 stages=3 hilbert    140.4
Phase 2 top 5 (all orders):
   BM=128 BN=64  BK=32 warps=8 stages=3 grouped:8    144.3
   BM=128 BN=64  BK=32 warps=8 stages=3 grouped:4    144.0
   BM=128 BN=64  BK=32 warps=8 stages=3 grouped:32    143.9
   BM=128 BN=64  BK=32 warps=8 stages=3 grouped:16    143.9
   BM=128 BN=64  BK=32 warps=8 stages=3 grouped:128    143.8
Phase 3, 10 call(s) per measurement: cublas  144.3  ours  143.5  median  99.4%  worst  99.2%  best  99.7%
Phase 3,  1 call(s) per measurement: cublas   97.7  ours   83.6  median  85.6%  worst  84.8%  best  86.1%

########## N=2048 ##########
Phase 1 top 5 (Hilbert order):
   BM=64  BN=64  BK=64 warps=4 stages=3 hilbert    181.5
   BM=64  BN=64  BK=64 warps=8 stages=3 hilbert    179.3
   BM=64  BN=64  BK=32 warps=4 stages=4 hilbert    178.8
   BM=64  BN=64  BK=32 warps=8 stages=4 hilbert    178.8
   BM=64  BN=64  BK=64 warps=4 stages=4 hilbert    178.1
Phase 2 top 5 (all orders):
   BM=64  BN=64  BK=64 warps=4 stages=3 grouped:16    184.7
   BM=64  BN=64  BK=64 warps=4 stages=3 hilbert    184.4
   BM=64  BN=64  BK=64 warps=4 stages=3 grouped:8    184.4
   BM=64  BN=64  BK=64 warps=4 stages=3 grouped:128    184.3
   BM=64  BN=64  BK=64 warps=4 stages=3 grouped:64    184.3
Phase 3, 10 call(s) per measurement: cublas  171.2  ours  182.7  median 106.7%  worst 105.4%  best 107.0%
Phase 3,  1 call(s) per measurement: cublas  159.6  ours  166.9  median 104.5%  worst 104.1%  best 105.1%

########## N=4096 ##########
Phase 1 top 5 (Hilbert order):
   BM=64  BN=128 BK=32 warps=4 stages=3 hilbert    206.3
   BM=64  BN=128 BK=64 warps=4 stages=3 hilbert    205.3
   BM=64  BN=128 BK=32 warps=4 stages=4 hilbert    205.1
   BM=128 BN=64  BK=64 warps=4 stages=3 hilbert    204.9
   BM=64  BN=128 BK=64 warps=8 stages=3 hilbert    204.7
Phase 2 top 5 (all orders):
   BM=64  BN=128 BK=32 warps=4 stages=3 hilbert    212.1
   BM=64  BN=128 BK=32 warps=4 stages=3 grouped:4    211.5
   BM=64  BN=128 BK=32 warps=4 stages=3 grouped:8    210.6
   BM=64  BN=128 BK=32 warps=4 stages=3 grouped:16    208.8
   BM=64  BN=128 BK=32 warps=4 stages=3 grouped:32    207.8
Phase 3, 10 call(s) per measurement: cublas  202.6  ours  205.5  median 101.4%  worst 101.3%  best 101.5%
Phase 3,  1 call(s) per measurement: cublas  201.1  ours  202.9  median 100.9%  worst 100.7%  best 101.1%

########## N=8192 ##########
Phase 1 top 5 (Hilbert order):
   BM=128 BN=128 BK=32 warps=4 stages=3 hilbert    216.1
   BM=128 BN=128 BK=32 warps=4 stages=4 hilbert    216.1
   BM=128 BN=128 BK=32 warps=8 stages=3 hilbert    215.9
   BM=128 BN=128 BK=32 warps=8 stages=4 hilbert    215.7
   BM=128 BN=128 BK=16 warps=4 stages=4 hilbert    213.5
Phase 2 top 5 (all orders):
   BM=128 BN=128 BK=32 warps=4 stages=3 grouped:32    217.1
   BM=128 BN=128 BK=32 warps=4 stages=4 grouped:32    216.9
   BM=128 BN=128 BK=32 warps=4 stages=3 grouped:16    216.5
   BM=128 BN=128 BK=32 warps=8 stages=3 grouped:32    216.2
   BM=128 BN=128 BK=32 warps=4 stages=4 grouped:16    216.2
Phase 3, 10 call(s) per measurement: cublas  208.0  ours  216.6  median 104.2%  worst 103.9%  best 104.2%
Phase 3,  1 call(s) per measurement: cublas  208.5  ours  215.5  median 103.4%  worst 103.3%  best 103.5%

########## N=16384 ##########
Phase 1 top 5 (Hilbert order):
   BM=128 BN=128 BK=32 warps=4 stages=4 hilbert    218.0
   BM=128 BN=128 BK=32 warps=4 stages=3 hilbert    218.0
   BM=128 BN=128 BK=32 warps=8 stages=3 hilbert    217.3
   BM=128 BN=128 BK=32 warps=8 stages=4 hilbert    217.2
   BM=128 BN=128 BK=16 warps=4 stages=3 hilbert    214.9
Phase 2 top 5 (all orders):
   BM=128 BN=128 BK=32 warps=4 stages=3 grouped:16    219.0
   BM=128 BN=128 BK=32 warps=4 stages=4 grouped:16    219.0
   BM=128 BN=128 BK=32 warps=4 stages=3 grouped:8    218.8
   BM=128 BN=128 BK=32 warps=4 stages=4 grouped:8    218.7
   BM=128 BN=128 BK=32 warps=4 stages=3 hilbert    218.0
Phase 3, 10 call(s) per measurement: cublas  212.1  ours  219.2  median 103.4%  worst 103.3%  best 103.4%
Phase 3,  1 call(s) per measurement: cublas  212.2  ours  219.3  median 103.4%  worst 103.3%  best 103.4%

================ FINAL ================
b2b = 10 back-to-back calls per measurement, single = 1 call
     N  cublas    ours  b2b med%  worst   best  single med%  config
   512    47.2    28.2      60.1   58.8   63.0         84.7  BM=32  BN=64  BK=32 warps=4 stages=4 grouped:32
  1024   144.3   143.5      99.4   99.2   99.7         85.6  BM=128 BN=64  BK=32 warps=8 stages=3 grouped:8
  2048   171.2   182.7     106.7  105.4  107.0        104.5  BM=64  BN=64  BK=64 warps=4 stages=3 grouped:16
  4096   202.6   205.5     101.4  101.3  101.5        100.9  BM=64  BN=128 BK=32 warps=4 stages=3 hilbert
  8192   208.0   216.6     104.2  103.9  104.2        103.4  BM=128 BN=128 BK=32 warps=4 stages=3 grouped:32
 16384   212.1   219.2     103.4  103.3  103.4        103.4  BM=128 BN=128 BK=32 warps=4 stages=3 grouped:16
```

## Step 10: ladder, final table and power (`final.py`), first run

Saved on the GPU box as `results/final_20261205_073258.json`.

```
GPU at start (W, C): (9.5, 35.0)

== N=4096, interleaved (10 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 207.5                   100.0   100.0   100.0  0.0e+00
k0 no tensor core       11.8                     5.7     5.4     5.7  7.2e-04
k1 tf32 (compiler)      62.0                    29.9    28.5    29.9  7.2e-04
k2 tl.dot              199.3                    96.0    91.7    96.4  0.0e+00
k2 tuned, 1 stage      197.5                    95.1    90.3    95.4  0.0e+00
k2 tuned, 3 stages     207.1                    99.8    95.2    99.9  0.0e+00
k3 grouped order       207.2                    99.8    95.2   100.0  0.0e+00
k4 const N             210.3                   101.4    96.6   101.4  0.0e+00
k5 hilbert             210.3                   101.4    96.6   101.5  0.0e+00

== N=8192, interleaved (10 rounds x 5 runs, 10 call(s) per measurement) ==
kernel                TFLOPS   % of baseline: median   worst    best  err
cublas                 210.7                   100.0   100.0   100.0  0.0e+00
k0 no tensor core       10.7                     5.1     5.0     5.1  4.8e-04
k1 tf32 (compiler)      49.3                    23.4    23.3    23.5  4.8e-04
k2 tl.dot              154.5                    73.4    72.7    74.1  0.0e+00
k2 tuned, 1 stage      186.0                    88.3    88.1    88.4  0.0e+00
k2 tuned, 3 stages     194.2                    92.1    91.9    92.3  0.0e+00
k3 grouped order       214.5                   101.7   101.4   102.0  0.0e+00
k4 const N             217.3                   103.2   102.9   103.4  0.0e+00
k5 hilbert             215.3                   102.3   102.1   102.3  0.0e+00

================ FINAL ================
b2b = 10 back-to-back calls per measurement, single = 1 call
     N  cublas    ours  b2b med%  worst   best  single med%  worst  W cublas  W ours  maxC  err      config
   512    46.9    28.2      60.1   58.7   61.2         82.1   80.7       252     184    75  0.0e+00  BM=32  BN=64  BK=32 warps=4 stages=4 grouped:32
  1024   144.3   143.4      99.3   99.0   99.9         85.7   82.9       387     364    65  0.0e+00  BM=128 BN=64  BK=32 warps=8 stages=3 grouped:8
  2048   172.0   185.4     107.8  107.3  108.2        104.2  103.7       475     575    75  0.0e+00  BM=64  BN=64  BK=64 warps=4 stages=3 grouped:16
  4096   203.8   206.6     101.4  101.1  101.4        100.6  100.5       575     575    76  0.0e+00  BM=64  BN=128 BK=32 warps=4 stages=3 hilbert
  8192   209.2   218.4     104.4  104.3  104.4        103.3  103.2       575     575    77  0.0e+00  BM=128 BN=128 BK=32 warps=4 stages=3 grouped:32
 16384   212.6   219.9     103.4  103.4  103.5        103.4  103.3       575     575    79  0.0e+00  BM=128 BN=128 BK=32 warps=4 stages=3 grouped:16
```

## Independent check with Nsight Systems (`trace_run.py` under `nsys`)

Nsight Systems 2025.3.2. cuBLAS and the tuned Kernel 5 run in turns in one
process, 3 warm-up calls and 30 timed calls each, with a synchronize after
every call. Times are GPU kernel durations recorded by the driver, in
nanoseconds. The third row in each table is the random-number kernel that
fills the inputs.

`nsys` printed two warnings (CPU sampling and CPU context-switch tracing not
supported); they concern CPU profiling, which this check does not use.

```
N=2048
 Time (%)  Total Time (ns)  Instances  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)  Name
     52.2        3,219,142         33  97,549.8  97,504.0    96,768    99,968        508.5  void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_128x128_32x4_nn_align8>(T1::Param…
     47.5        2,928,936         33  88,755.6  88,512.0    87,840    91,712        774.6  matmul_kernel5
      0.3           15,424          2   7,712.0   7,712.0     7,680     7,744         45.3  void at::native::<unnamed>::distribution_elementwise_grid_stride_kernel<float, (int)4, void at::nat…

N=4096
 Time (%)  Total Time (ns)  Instances  Avg (ns)   Med (ns)   Min (ns)  Max (ns)  StdDev (ns)  Name
     50.3       20,736,685         33  628,384.4  627,938.0   621,729   636,801      2,303.7  void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_128x64_64x3_nn_align8>(T1::Params)
     49.6       20,434,732         33  619,234.3  618,753.0   615,553   626,338      1,962.9  matmul_kernel5
      0.1           44,928          2   22,464.0   22,464.0    22,432    22,496         45.3  void at::native::<unnamed>::distribution_elementwise_grid_stride_kernel<float, (int)4, void at::nat…

N=8192
 Time (%)  Total Time (ns)  Instances   Avg (ns)     Med (ns)    Min (ns)   Max (ns)   StdDev (ns)  Name
     50.8      163,475,911         33  4,953,815.5  4,985,163.0  4,794,155  5,073,835    100,383.4  void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_128x64_64x3_nn_align8>(T1::Params)
     49.1      158,076,157         33  4,790,186.6  4,811,883.0  4,688,138  4,870,251     64,042.4  matmul_kernel5
      0.1          167,776          2     83,888.0     83,888.0     82,432     85,344      2,059.1  void at::native::<unnamed>::distribution_elementwise_grid_stride_kernel<float, (int)4, void at::nat…
```

Median kernel time, cuBLAS divided by ours:

| N | cuBLAS kernel (ns) | ours (ns) | ours as % of cuBLAS speed | our stopwatch in `final.py` (b2b / single) |
|---|---|---|---|---|
| 2048 | 97,504 | 88,512 | 110.2% | 107.8% / 104.2% |
| 4096 | 627,938 | 618,753 | 101.5% | 101.4% / 100.6% |
| 8192 | 4,985,163 | 4,811,883 | 103.6% | 104.4% / 103.3% |

## Fixed configuration at every size (`general.py`)

One set of settings for all sizes, no per-size tuning. "one kernel" is
`k6_general.py` (N passed at run time, compiled once). "one config" is
`k5_order.py` with the same settings (N known at compile time).

```
torch 2.11.0+cu130 | triton 3.6.0 | NVIDIA GeForce RTX 5090
fixed settings: {'BM': 64, 'BN': 128, 'BK': 32, 'order': 'hilbert', 'num_warps': 4, 'num_stages': 3}

== 10 call(s) per measurement, 20 paired rounds ==
     N  cublas | one kernel   med%  worst | one config   med%  worst | err
   512    48.1 |       27.7   57.6   54.1 |       28.1   58.5   57.4 | 0.0e+00
  1024   145.9 |      132.2   90.6   90.1 |      130.9   89.7   89.4 | 0.0e+00
  2048   173.4 |      169.5   97.8   97.1 |      171.8   99.2   98.3 | 0.0e+00
  4096   209.4 |      208.3   99.5   99.0 |      211.9  101.2  100.1 | 0.0e+00
  8192   213.5 |      214.6  100.5  100.3 |      218.5  102.4  102.1 | 0.0e+00
 16384   214.1 |      210.8   98.5   98.3 |      215.0  100.4  100.2 | 0.0e+00

== 1 call(s) per measurement, 20 paired rounds ==
     N  cublas | one kernel   med%  worst | one config   med%  worst | err
   512    20.7 |       13.0   62.7   60.7 |       13.6   65.9   62.9 | 0.0e+00
  1024    95.6 |       76.1   79.7   77.7 |       76.3   80.1   77.5 | 0.0e+00
  2048   159.4 |      150.6   94.4   93.5 |      152.7   95.8   95.0 | 0.0e+00
  4096   204.7 |      202.4   98.8   98.3 |      205.8  100.5   99.9 | 0.0e+00
  8192   208.7 |      209.8  100.5  100.3 |      213.4  102.3  102.0 | 0.0e+00
 16384   212.7 |      209.7   98.6   98.4 |      213.9  100.6  100.4 | 0.0e+00
```
