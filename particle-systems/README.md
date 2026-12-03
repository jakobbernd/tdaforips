# particle-systems

Simulations of the two particle systems. The output goes to `../data/` and is
analysed in `../tda/`.

```
cluster-coarsening-paper/   Example 1: cluster formation and coarsening (Gerber et al., arXiv:2510.17629)
formation-paper/            Example 2: pattern formation (Großmann et al., arXiv:1504.03034)
runs/                       raw solver output (not in the repository)
```

## Example 1: cluster-coarsening-paper

`upstream/` is the code of the paper with the Julia package `AggDiff`. Own code:

| file | purpose |
|---|---|
| `experiment.jl` | PDE solution (Scharfetter-Gummel) and particle simulation |
| `convert.jl` | `.jld2` → `.npz`, embedding of the torus as a circle in the plane |
| `export_positions_only.jl` | particle positions in [0, 1) as `.npy` |
| `to_npy.py` | `runs/` → `../data/coarsening/` |

In the Julia REPL, started in `cluster-coarsening-paper/`:

```julia
using Pkg; Pkg.activate("upstream/experiments"); Pkg.develop(path="upstream/AggDiff")
include("experiment.jl")
include("convert.jl")
```

The scripts write to `runs/cluster-coarsening-paper/`. The thesis uses the PDE
solution from there (`SG.npz`) and the particles in the subfolder
`run_3_good/`: copy a new particle run there, run `export_positions_only.jl`
and then `python to_npy.py`.

## Example 2: formation-paper

| file | purpose |
|---|---|
| `abm_solver.py` | particle model (Euler-Maruyama) |
| `mfl_solver.py` | mean-field limit (finite volume) |
| `verify_abm.py`, `verify_mfl.py` | verification of the two solvers |
| `run_experiment.py` | the run of the thesis and export to `../data/formation/` |
| `run_paper_L10.ipynb` | four parameter sets of the paper with L = 10 |

The run of the thesis has L = 8, ρ₀ = 600, T = 40, 161 frames and seed 1; a
second realisation of the ABM with seed 2 serves as a baseline.
`python run_experiment.py` starts a solver only if its output folder in
`runs/formation-paper/` is missing and writes the first 40 frames to
`../data/formation/`.

All other files in `../data/` (`kde.npy`, `mfl_smooth.npy`, `sampled_*.npy`)
are created in `../tda/preprocessing/`.
