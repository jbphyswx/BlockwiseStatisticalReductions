# Examples

Each script is self-contained and runnable:

```bash
julia --project=examples examples/basic.jl
```

| Script | Shows |
|---|---|
| `basic.jl` | one array, several tile sizes, reading the results |
| `multifield.jl` | variances and a covariance of two fields in one pass |
| `sliding.jl` | overlapping and anchored windows |
| `prepared.jl` | one plan reused over many inputs, allocation-free |
| `labelled.jl` | axis names, physical coordinates, sizes in physical units |
| `weights.jl` | weighted statistics and skipping gaps |
| `backends.jl` | serial and threaded backends, and what `AutoBackend` picks |
| `distributed.jl` | a tensor split across worker processes |
