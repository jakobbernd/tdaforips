"""The pattern formation experiment of the thesis.

Runs the ABM and the MFL solver with the same parameters and writes the first
N_FRAMES frames to data/formation:

    abm.npy     (N_FRAMES, N, 2)     particle positions
    mfl.npy     (N_FRAMES, Nx, Nx)   density
    abm_2.npy   (N_FRAMES, N, 2)     second realisation of the ABM (baseline)

The raw output is kept in runs/formation-paper; a solver only runs if its
output directory is missing.

Run:  python run_experiment.py [output directory]
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs" / "formation-paper" / "new_try"
RUN_2 = HERE.parent / "runs" / "formation-paper" / "new_try_seed2"
DATA = HERE.parents[1] / "data" / "formation"

PHYSICS = dict(L=8.0, rho0=600.0, mu_plus=0.166667, mu_minus=0.0133333,
               xi_a=0.45, xi_r=0.1, kappa_0=2.5, D_phi=1.0)
SEED = 1          # seed of the runs of the thesis
SEED_2 = 2        # second realisation of the ABM
T = 40.0          # length of both runs
SAVE_DT = 0.25    # time between two frames
N_FRAMES = 40     # frames used in the thesis, t = 0, ..., 9.75


def simulate():
    """Start the runs whose output directory is missing."""
    for run, seed in ((RUN, SEED), (RUN_2, SEED_2)):
        if not (run / "abm" / "meta.json").exists():
            from abm_solver import run_abm
            run_abm(**PHYSICS, seed=seed, dt=5e-3, T=T, save_dt=SAVE_DT,
                    out=str(run / "abm"), print_every=1000)
    if not (RUN / "mfl" / "meta.json").exists():
        from mfl_solver import run_mfl
        run_mfl(**PHYSICS, seed=SEED, dt=2e-2, dx=0.1, n_phi=64, limiter="mc", cfl=0.4,
                T=T, save_dt=SAVE_DT, init="shot_noise", k_band=8.0,
                out=str(RUN / "mfl"), print_every=1000)


def export(out_dir):
    """Write the first N_FRAMES frames of the runs to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for run, name in ((RUN, "abm.npy"), (RUN_2, "abm_2.npy")):
        abm = np.load(run / "abm" / "positions.npy", mmap_mode="r")[:N_FRAMES]
        np.save(out_dir / name, abm)
        print(name, abm.shape)
    mfl = np.load(RUN / "mfl" / "density.npy", mmap_mode="r")[:N_FRAMES]
    np.save(out_dir / "mfl.npy", mfl)
    print("mfl.npy", mfl.shape)


if __name__ == "__main__":
    simulate()
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)
