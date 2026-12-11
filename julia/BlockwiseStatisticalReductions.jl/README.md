# BlockwiseStatisticalReductions.jl

*Mergeable statistics of an N-dimensional tensor over **many window sizes at once**, computed by a planned
tree of reductions that touches the data as close to once as possible — on CPU, GPU, and across processes.*

[![Build Status](https://github.com/jbphyswx/BlockwiseStatisticalReductions/actions/workflows/CI.yml/badge.svg)](https://github.com/jbphyswx/BlockwiseStatisticalReductions/actions/workflows/CI.yml)
[![Dev Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://jbphyswx.github.io/BlockwiseStatisticalReductions/dev/)
[![Coverage](https://codecov.io/gh/jbphyswx/BlockwiseStatisticalReductions/branch/main/graph/badge.svg)](https://codecov.io/gh/jbphyswx/BlockwiseStatisticalReductions)

```julia
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR

x = randn(4096, 4096)
r = BSR.blockstats(x, [2, 4, 8, 16, 32, 64]; stats = (BSR.Mean(), BSR.Var()))

r[(8, 8)].mean        # 512×512 array of tile means
r[(64, 64)].var       # 64×64 array of tile variances
```

![Tile means at four scales, from one pass over the field](docs/src/assets/scales.png)

## Why it is fast

Every statistic here is a mergeable monoid over sufficient statistics — a variance is `(n, mean, M2)`, and
two of those combine into one without revisiting the data. So a 64-cell tile is the merge of two 32-cell
tiles, a 12-cell window is a 8-cell window merged with a 4-cell one shifted by 8, and the sizes you asked
for can be built from each other instead of from the input.

The planner searches that space and picks the cheapest tree. Ask for five tile sizes and it will find the
one extra size that lets four of them share a parent:

![The plan for five tile sizes, against one pass each](docs/src/assets/plan.png)

The result is that cost stops growing with the number of scales:

![Cost against the number of scales requested](docs/src/assets/cost.png)

## What you can ask for

Tiles, overlapping windows at any stride, dense windows, windows at hand-picked anchors — all the same
geometry object, all planned together, in any number of dimensions and with a different size per axis:

![Tiles, strided windows, anchors and anisotropic windows](docs/src/assets/windows.png)

```julia
BSR.blockstats(x, BSR.ScaleSet(BSR.Sizes([16]); placement = BSR.Stride(4)); stats = (BSR.Mean(), BSR.Var()))
BSR.blockstats(x, BSR.ScaleSet((BSR.Dyadic(max = 64), BSR.Dyadic(max = 64), BSR.Fixed(1)); combine = BSR.Product()); stats = (BSR.Mean(),))
BSR.blockstats(x, spec; stats = (BSR.Mean(),), edge = BSR.Partial())     # keep the clipped edge, with its true counts
```

## What it computes

- **Many statistics, one pass.** Count, sum, mean, variance, standard deviation, min/max/extrema, raw and
  central moments, skewness, kurtosis, covariance, correlation, product mean — and the raw numerators
  behind them. Statistics of different fields fuse: `Var(:u)`, `Var(:w)` and `Cov(:u, :w)` cost one pass
  over both arrays, not three.

  ```julia
  BSR.blockstats((u = u, w = w), [8]; stats = (var_u = BSR.Var(:u), var_w = BSR.Var(:w), flux = BSR.Cov(:u, :w)))
  ```

- **Numerics that hold up.** Welford lifts, Chan/Pébay merges, two-pass second moments inside each box,
  and shifted accumulation so a `Float32` input with a large offset stays accurate in `Float32`.
- **Labelled axes.** Name the axes, give them coordinates, ask for sizes in physical units, and get back
  the true bounds of every output cell. Reads `DimArray`s, NetCDF variables and Zarr arrays directly.
- **Weights and gaps.** Per-element or separable per-axis weights, frequency and reliability corrections,
  and non-finite observations skipped per statistic.
- **Backends.** Serial, threaded (OhMyThreads), GPU (KernelAbstractions / CUDA), and two ways to span
  processes (MPI over a partitioned tensor, Distributed over scattered slabs) — all through the
  [ComputationalBackends.jl](https://github.com/jbphyswx/ComputationalBackends.jl) vocabulary.
- **Allocation-free steady state.** `prepare` once, `blockstats!` per input, zero bytes per call.

## Installation

```julia
import Pkg
Pkg.add(url = "https://github.com/jbphyswx/BlockwiseStatisticalReductions", subdir = "julia/BlockwiseStatisticalReductions.jl")
```

## Documentation

Concepts, worked examples and the API reference are in `docs/`; build them with
`julia --project=docs docs/make.jl`. Runnable scripts live in [`examples/`](examples), and
[`AGENTS.md`](AGENTS.md) describes the layering.

A Python implementation of the same idea lives in `python/` at the repository root; it is independent of
this package.
