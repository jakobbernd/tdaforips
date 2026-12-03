"""Export the raw output of the coarsening experiment to data/coarsening.

Input (runs/cluster-coarsening-paper):
    run_3_good/particles_coalescence.npz   particles on the circle
    run_3_good/particles_positions.npy     particle positions in [0, 1)
    SG.npz                                 PDE solution

Output:
    abm.npy      (nt, J, 2)   particles on the unit circle
    abm_1d.npy   (nt, J)      particle positions in [0, 1)
    mfl.npy      (nt, M, M)   PDE solution lifted to the plane
    mfl_1d.npy   (nt, N)      PDE solution on the N cells of [0, 1)

Run:  python to_npy.py [output directory]
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "cluster-coarsening-paper"
DATA = HERE.parents[1] / "data" / "coarsening"


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    out_dir.mkdir(parents=True, exist_ok=True)

    abm = np.load(RUNS / "run_3_good" / "particles_coalescence.npz")["xy"]
    np.save(out_dir / "abm.npy", abm)
    print("abm.npy", abm.shape)

    abm_1d = np.load(RUNS / "run_3_good" / "particles_positions.npy")
    np.save(out_dir / "abm_1d.npy", abm_1d)
    print("abm_1d.npy", abm_1d.shape)

    sg = np.load(RUNS / "SG.npz")
    mfl = sg["field"].transpose(2, 0, 1)      # convert.jl stores (M, M, nt)
    np.save(out_dir / "mfl.npy", mfl)
    print("mfl.npy", mfl.shape)

    mfl_1d = sg["density"]
    np.save(out_dir / "mfl_1d.npy", mfl_1d)
    print("mfl_1d.npy", mfl_1d.shape)
