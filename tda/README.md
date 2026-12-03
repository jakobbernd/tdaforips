# tda


| | Example 1 (coarsening) | Example 2 (formation) |
|---|---|---|
| **Computation 1 [A]** point clouds, standard persistence | `1A_coarsening.ipynb` (Ripser) | `1A_formation.ipynb` (EuclideanPH1) |
| **Computation 1 [B]** densities, standard persistence | `1B_coarsening.ipynb` (GUDHI) | `1B_formation.ipynb` (GUDHI, periodic) |
| **Computation 2 [A]** point clouds, zigzag persistence | `2A_coarsening.ipynb` (FastZigZag) | `2A_formation.ipynb` (runs out of memory) |
| **Computation 2 [B]** densities, zigzag persistence | `2B_coarsening.ipynb` (ZigVid) | `2B_formation.ipynb` (ZigVid) |



```
config.py         all settings of the two examples
lib/
  standard.py     Computation 1: Ripser, EuclideanPH1, GUDHI
  zigzag.py       Computation 2: FastZigZag, ZigVid
  bottleneck.py   bottleneck distance
  convert.py      KDE and sampling
  figures.py      figures of the thesis
  plots.py        basic plots
  explore.py      sliders for radius and threshold
preprocessing/    conversion between point clouds and densities, writes to ../data/
flashcubical/     Computation 1 [B] with FlashCubical, for comparison
external/         flash-cubical, zigvid, EuclideanPH1 (third-party code, unchanged)
```

## Data

The notebooks read from `../data/<example>/`:

| file | content | created by |
|---|---|---|
| `abm.npy` | particles, `(T, N, 2)` | `particle-systems` |
| `mfl.npy` | density, `(T, ny, nx)` | `particle-systems` |
| `abm_1d.npy`, `mfl_1d.npy` | Example 1: positions and density on [0, 1) | `particle-systems` |
| `kde.npy` | density of `abm` (KDE with fixed bandwidth) | `preprocessing/` |
| `mfl_smooth.npy` | `mfl` smoothed with the kernel of the KDE | `preprocessing/` |
| `sampled_snapshot.npy` | point cloud sampled from `mfl`, frame by frame | `preprocessing/` |
| `sampled_trajectory.npy` | Example 1: sampled points that keep their identity | `preprocessing/` |
| `abm_2.npy`, `kde_2.npy` | Example 2: second realisation of the ABM (baseline) | `particle-systems`, `preprocessing/` |

For Example 1, `kde.npy`, `mfl_smooth.npy` and `mfl.npy` (410 MB each) are not
in the repository. Run `preprocessing/coarsening.ipynb` once to create the
first two; `mfl.npy` is not needed.

The snapshot samples of the thesis were drawn without a seed, so the files in
`../data/` are needed to reproduce Computation 1 [A].



## Running

- Figures are written to `media/` (or to the folder in the environment
  variable `TDA_MEDIA_DIR`).
- The green lines of the bottleneck matchings are not unique and depend on the
  hash seed; set `PYTHONHASHSEED=0` to reproduce the figures exactly.
- Without a user interface (nbconvert) set `TDA_NO_WIDGETS=1`.
- `2B_formation` labels its figures with LaTeX and needs a LaTeX installation.
- All notebooks run in under a minute, except `1A_formation`: EuclideanPH1
  takes about 2.5 minutes per point cloud (about three hours for all 120). Its
  raw output is cached in `results/1A/formation/<side>/raw/`.

## Environment

```
conda env create -f environment.yml
pip install -e external/zigvid            # needs Rust (maturin)
pip install -e external/flash-cubical     # only for flashcubical/; needs CMake and a C++ compiler

cd external/EuclideanPH1                  # needs CGAL, Boost, GMP, MPFR
g++ -std=c++17 -O3 Final_algorithm_2D.cpp -o Final_algorithm_2D \
  -I. -I$(brew --prefix)/include -L$(brew --prefix)/lib -lmpfr -lgmp
```


