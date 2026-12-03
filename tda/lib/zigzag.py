"""Computation 2: zigzag persistence of the whole time series.

[A] point clouds   FastZigZag (Dionysus) on VR(X_t, eps)
[B] densities      ZigVid on the binary video

Diagrams are lists [h0, h1] of (n, 2) arrays with bars [birth, death) in time steps.
"""

import tempfile
from pathlib import Path

import numpy as np


# --- [A] FastZigZag ---
def zigzag_filtration(points_seq, eps, max_dimension=2, verbose=False):
    """Simplices of VR(X_t, eps) with insertion and removal times (Dionysus format).

    times[i] = [b1, d1, b2, d2, ...]: simplex i is present for b_j <= t < d_j.
    Point i must be the same particle in every frame.
    """
    from gudhi import RipsComplex

    intervals = {}                                # simplex -> [b1, d1, b2, d2, ...]
    for t in range(points_seq.shape[0]):
        rc = RipsComplex(points=points_seq[t], max_edge_length=2.0 * eps)
        st = rc.create_simplex_tree(max_dimension=max_dimension)
        for simplex, _ in st.get_filtration():
            key = tuple(simplex)
            iv = intervals.get(key)
            if iv is None:
                intervals[key] = [t, t + 1]
            elif iv[-1] == t:                     # still present: extend
                iv[-1] = t + 1
            else:                                 # new interval
                iv.extend([t, t + 1])
    if verbose:
        events = sum(len(v) for v in intervals.values())
        print(f"{len(intervals)} distinct simplices, {events} insertions and removals")

    # faces before cofaces
    items = sorted(intervals.items(), key=lambda kv: len(kv[0]))
    return [list(k) for k, _ in items], [v for _, v in items]


def fastzigzag_diagrams(points_seq, eps, verbose=False):
    """Zigzag diagrams [h0, h1] of the VR complexes at fixed scale eps."""
    import dionysus as d

    simplices, times = zigzag_filtration(points_seq, eps, verbose=verbose)
    cone = d.fast_zigzag(simplices, times)
    r, v = d.homology_persistence(cone, method="matrix_v")
    dgms = d.init_zigzag_diagrams(r, cone, diagonal=False)

    out = []
    for dim in range(2):
        pts = []
        if dim < len(dgms):
            for _, dgm in dgms[dim].items():
                pts += [[float(p.birth), float(p.death)] for p in dgm if p.birth != p.death]
        out.append(np.asarray(pts, dtype=float).reshape(-1, 2))
    return out


# --- [B] ZigVid ---
def binarize(density, threshold, ring=False):
    """Binary video (uint8): density > threshold is black (0), the rest white (255).

    ring=True adds a white border of one pixel, which merges all white regions
    touching the boundary.
    """
    video = np.full(density.shape, 255, dtype=np.uint8)
    video[density > threshold] = 0
    if ring:
        video = np.pad(video, ((0, 0), (1, 1), (1, 1)), constant_values=255)
    return video


def zigvid_barcode(video):
    """Raw ZigVid output for a binary video (features of the black pixels)."""
    import zigvid
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for t in range(video.shape[0]):
            paths.append(str(Path(tmp) / f"frame_{t:05d}.png"))
            Image.fromarray(video[t]).save(paths[-1])
        return zigvid.compute_barcode_from_paths(
            paths=paths,
            foreground_color="black",
            foreground_connectivity="4",
            foreground_composition_type="union",
            padding=None,
            num_threads=-1,
            dim=None,
        )


def zigvid_diagrams(res, n_frames, drop_ambient=True):
    """ZigVid output -> [h0, h1] with bars [b, d) in time steps.

    ZigVid returns closed intervals [i, j] of zigzag positions 0..2T-2, i.e.
    b = ceil(i / 2), d = floor(j / 2) + 1.  drop_ambient removes the H1 bar
    [0, 2(T - 1)] of the background component.
    """
    out = []
    for dim in range(2):
        pts = []
        for key, arr in res.get(f"h{dim}", {}).items():
            a = np.asarray(arr, dtype=float).reshape(-1, 2)
            if not len(a):
                continue
            if drop_ambient and dim == 1 and key == "cc":
                hit = np.flatnonzero((a[:, 0] == 0.0) & (a[:, 1] == 2.0 * (n_frames - 1)))
                if len(hit):
                    a = np.delete(a, hit[0], axis=0)       # one bar only
            if len(a):
                pts.append(a)
        a = np.vstack(pts) if pts else np.empty((0, 2))
        a = np.column_stack([np.ceil(a[:, 0] / 2), np.floor(a[:, 1] / 2) + 1])
        out.append(a[a[:, 0] < a[:, 1]])
    return out


def min_length(dgms, length):
    """Keep the bars with death - birth >= length."""
    return [a[np.abs(a[:, 1] - a[:, 0]) >= length] for a in dgms]


def betti_numbers(dgm, duration):
    """Number of bars [b, d) alive in every frame t = 0, ..., duration - 1."""
    bars = np.asarray(dgm, dtype=float).reshape(-1, 2)
    t = np.arange(duration)
    return ((bars[:, 0][None, :] <= t[:, None]) & (t[:, None] < bars[:, 1][None, :])).sum(axis=1)
