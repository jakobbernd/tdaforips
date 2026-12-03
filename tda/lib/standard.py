"""Computation 1: standard persistence of single frames.

[A] point clouds   Ripser (Example 1), EuclideanPH1 (Example 2)
[B] densities      GUDHI (cubical complex, with periodic boundary for Example 2)
"""

import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PH1_BINARY = Path(__file__).resolve().parents[1] / "external" / "EuclideanPH1" / "Final_algorithm_2D"


# --- diagrams on disk: one .npz per frame with keys h0, h1 ---
def save_diagrams(path, dgms):
    """Save [h0, h1, ...] or {"h1": ...} as .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(dgms, dict):
        dgms = {f"h{i}": a for i, a in enumerate(dgms)}
    np.savez(path, **dgms)


def load_diagram(path, dim):
    """Diagram of degree dim as (n, 2) array; empty if missing."""
    with np.load(path) as f:
        key = f"h{dim}"
        if key not in f.files:
            return np.empty((0, 2))
        return np.asarray(f[key], dtype=float).reshape(-1, 2)


# --- [A] Ripser ---
def ripser_diagrams(points):
    """[h0, h1] of the Vietoris-Rips filtration.

    Ripser uses edge lengths: alpha corresponds to VR(X, alpha / 2).
    """
    from ripser import ripser
    return ripser(points)["dgms"]


# --- [A] EuclideanPH1 ---
def euclideanph1_diagram(points, raw_file, binary=PH1_BINARY, k=0):
    """H1 diagram of the Vietoris-Rips filtration of a planar point cloud.

    The raw output is cached in raw_file.  k = 0: the program picks k = sqrt(n).
    """
    raw_file = Path(raw_file)
    if not raw_file.exists():
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(Path(tmp) / "points.csv", np.asarray(points, dtype=float),
                       delimiter=",", fmt="%.17g")
            subprocess.run([str(binary), "points.csv", str(k)], cwd=tmp, check=True,
                           stdout=subprocess.DEVNULL)
            shutil.move(str(Path(tmp) / "out_points.txt"), raw_file)
    if raw_file.stat().st_size == 0:
        return np.empty((0, 2))
    return np.loadtxt(raw_file, delimiter=",", ndmin=2)


def euclideanph1_series(points_seq, frames, raw_dir, n_jobs=4):
    """{t: H1 diagram}; n_jobs runs in parallel."""
    raw_dir = Path(raw_dir)
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        dgms = pool.map(lambda t: euclideanph1_diagram(points_seq[t], raw_dir / f"out_{t}.txt"),
                        frames)
        return dict(zip(frames, dgms))


def drop_near_diagonal(dgm, min_persistence):
    """Remove the points with death - birth < min_persistence."""
    return dgm[(dgm[:, 1] - dgm[:, 0]) >= min_persistence] if len(dgm) else dgm


# --- [B] cubical persistence ---
def normalize_mass(density, mass):
    """Scale every frame of a density (T, ny, nx) to the given total mass."""
    factor = np.divide(mass, np.sum(density, axis=(1, 2)))
    return np.multiply(density, factor[:, np.newaxis, np.newaxis])


def persistence_to_arrays(pers, max_dim=1, keep_ephemeral=False, drop_inf=False):
    """Output of FlashCubical or GUDHI -> list [h0, h1] of (n, 2) arrays."""
    pers = getattr(pers, "values", pers)
    if len(pers) and isinstance(pers[0][1], (tuple, list, np.ndarray)):
        # GUDHI: [(dim, (birth, death)), ...]
        vals = np.array([(b, d, dim) for dim, (b, d) in pers], dtype=float)
    else:
        # rows (birth, death, dim)
        vals = np.array(pers, dtype=float)
    vals = vals.reshape(-1, 3)
    dims = vals[:, 2].astype(int)

    out = []
    for dim in range(max_dim + 1):
        pts = vals[dims == dim, :2]
        if not keep_ephemeral:
            pts = pts[pts[:, 0] != pts[:, 1]]
        if drop_inf:
            pts = pts[np.isfinite(pts[:, 1])]
        out.append(np.ascontiguousarray(pts, dtype=float).reshape(-1, 2))
    return out


def cubical_diagrams(image, superlevel=False, periodic=False):
    """[h0, h1, h2] of the cubical V-filtration of a 2D array (GUDHI).

    superlevel  sublevel filtration of -image; the diagram holds negated values
    periodic    opposite sides are identified (torus)

    Points with birth = death are dropped; essential classes have death inf.
    """
    import gudhi
    values = np.asarray(image, dtype=float)
    if superlevel:
        values = -values
    if periodic:
        cc = gudhi.PeriodicCubicalComplex(vertices=values, periodic_dimensions=[True, True])
    else:
        cc = gudhi.CubicalComplex(vertices=values)
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
    out = []
    for dim in range(3):
        d = np.asarray(cc.persistence_intervals_in_dimension(dim), dtype=float).reshape(-1, 2)
        out.append(d[d[:, 0] != d[:, 1]])
    return out
