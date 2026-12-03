"""Figures of the experiments chapter.

Every function draws one figure and returns it; those with a `path` also save it.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import persim
from matplotlib.collections import LineCollection, PatchCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.transforms import Bbox
from scipy.spatial import cKDTree

from . import bottleneck as B
from .plots import plot_barcode, plot_point_cloud, plot_single_matrix
from .zigzag import betti_numbers, binarize


def _save(fig, path, **kwargs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, **kwargs)


def _cropped(fig, extra_right=0.0, pad=0.1):
    """Bounding box of the drawn content, padded, with extra space on the right."""
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer()).padded(pad)
    return Bbox([[tight.x0, tight.y0], [tight.x1 + extra_right, tight.y1]])


# Axes rectangle of the single-panel figures, so that the frames of a density
# plot and of a diagram coincide when placed side by side.
FRAME = [0.15, 0.11, 0.80, 0.80]
FRAME_FIGSIZE = (5, 5)


def _full_diagonal(ax):
    """Replace the diagonal drawn by persim by one across the whole axes."""
    for line in list(ax.lines):
        x, y = line.get_xdata(), line.get_ydata()
        if line.get_linestyle() == "--" and len(x) == 2 and np.allclose(x, y):
            line.remove()
    ax.axline((0, 0), slope=1, color="k", linestyle="--", lw=1, zorder=0)


# --- Computation 1 ---
TEXTWIDTH = 6.32        # text width of the thesis (inches)


def bottleneck_plot(times, dists, highlight, path, title, ylabel=r"$d_B$",
                    xlabel="Time t", baseline=None, height=0.9):
    """Bottleneck distance over time; the frames in `highlight` are marked in red.

    Drawn for the full text width: flat axes (`height` inches in print) and fonts
    of 6.5 to 8 pt in print.  baseline = (distances, label) adds a second curve.
    """
    ht = [t for t in times if t in highlight]
    hd = [d for t, d in zip(times, dists) if t in highlight]
    wf = 10.0
    k = wf / TEXTWIDTH                                   # drawn size / printed size
    left, right, top, bottom = 0.38 * k, 0.13 * k, 0.17 * k, (0.31 if xlabel else 0.17) * k
    hf = top + height * k + bottom
    fig = plt.figure(figsize=(wf, hf))
    ax = fig.add_axes([left / wf, bottom / hf, (wf - left - right) / wf, height * k / hf])
    if baseline is not None:
        ax.plot(times, baseline[0], "o-", lw=1, ms=3, mfc="white", color="0.72",
                label=baseline[1], zorder=1)
    ax.plot(times, dists, "o-", lw=1, ms=3, mfc="white", color="black",
            label="ABM vs. MFL" if baseline is not None else None)
    ax.plot(ht, hd, "o", ms=4, color="tab:red", zorder=3, mec="black")
    if baseline is not None:
        ax.legend(loc="lower right", fontsize=6.5 * k)
    ax.set_xlabel(xlabel, fontsize=7.5 * k, labelpad=1.5 * k)
    ax.set_ylabel(ylabel, fontsize=7.5 * k, labelpad=1.5 * k)
    ax.set_title(title, fontsize=8 * k)
    ax.margins(x=0.02)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(labelsize=6.5 * k, width=0.45 * k, length=2.2 * k, pad=1.6 * k)
    for spine in ax.spines.values():
        spine.set_linewidth(0.45 * k)
    ax.grid(alpha=0.3)
    _save(fig, path, dpi=300)
    return fig


def matching_panels(pairs, dim, path, include_inf=False, lim=None, tick_step=None,
                    ticks=None, share_y=True, figheight=4.5, extra_right=0.2, frame=False,
                    like=None, axis_labels=True):
    """Diagrams of ABM and MFL with the optimal matching, one panel per frame.

    pairs        {t: (diagram ABM, diagram MFL)}
    include_inf  also match the infinite points (drawn on a line at the top)
    lim          common axis limits; default: range of all finite values
    share_y      True: y label and tick labels only in the left panel;
                 "label": only the y label is left out
    frame        single panel at the fixed rectangle FRAME, not cropped
    like         figure of pointcloud_panels or matrix_panels: the diagrams get
                 the size and spacing of its panels
    axis_labels  False: no "Birth" and "Death"
    """
    times = list(pairs)
    n = len(times)
    if lim is None:
        werte = np.concatenate([d[np.isfinite(d)] for pair in pairs.values() for d in pair]
                               or [np.array([0.0, 1.0])])
        lo, hi = min(0.0, werte.min()), werte.max()
        pad = 0.05 * (hi - lo)
        lim = (lo - pad, hi + pad)
        y_inf = hi
    else:
        y_inf = lim[1]

    if frame and n != 1:
        raise ValueError("frame=True needs exactly one frame")
    fig, axes = plt.subplots(1, n, figsize=FRAME_FIGSIZE if frame else (4 * n, figheight),
                             squeeze=False)
    for ax, t in zip(axes.flat, times):
        a_all, b_all = pairs[t]
        a, b = B.finite(a_all), B.finite(b_all)
        if include_inf:
            dist, d_fin, d_inf = B.bottleneck_with_inf(a_all, b_all)
        else:
            dist = d_fin = B.bottleneck(a, b)
            d_inf = 0.0

        # matching of the finite points
        if len(a) and len(b):
            _, matching = persim.bottleneck(a, b, matching=True)
            persim.bottleneck_matching(a, b, matching, labels=["ABM", "MFL"], ax=ax)
        elif len(a) or len(b):
            persim.plot_diagrams([a, b], labels=["ABM", "MFL"], ax=ax)
        else:
            ax.text(0.5, 0.6, "both empty", ha="center", transform=ax.transAxes)
        _full_diagonal(ax)

        # infinite points on a line at the top
        if include_inf:
            ia = np.sort(a_all[np.isinf(a_all[:, 1]), 0])
            ib = np.sort(b_all[np.isinf(b_all[:, 1]), 0])
            if len(ia) or len(ib):
                decisive = len(ia) == len(ib) and len(ia) > 0 and d_inf > d_fin
                if decisive:          # the infinite pair determines the distance
                    for line in ax.lines:
                        r, g, bl = to_rgb(line.get_color())
                        if r > 0.7 and g < 0.35 and bl < 0.35:
                            line.set_color("C2"); line.set_linestyle("--"); line.set_linewidth(1)
                ax.axhline(y_inf, color="gray", linestyle=":", lw=1, zorder=0)
                if len(ia) == len(ib):
                    diffs = np.abs(ia - ib)
                    k = int(np.argmax(diffs)) if len(diffs) else -1
                    for i, (x1, x2) in enumerate(zip(ia, ib)):
                        bn = decisive and i == k
                        ax.plot([x1, x2], [y_inf, y_inf], color="C3" if bn else "C2",
                                linestyle="-" if bn else "--", lw=2 if bn else 1, zorder=2)
                ax.scatter(ia, np.full(len(ia), y_inf), s=20, color="C0", zorder=3)
                ax.scatter(ib, np.full(len(ib), y_inf), s=20, color="C1", zorder=3)
                ax.text(lim[0] + 0.02 * (lim[1] - lim[0]), y_inf, r"$\infty$",
                        va="bottom", ha="left", fontsize=10)

        ax.set_title(f"t = {t}: Bottleneck (H{dim}) = {dist:.4f}", fontsize=12 if frame else 10)
        ax.set_xlabel("Birth" if axis_labels else "")
        ax.set_ylabel("Death" if axis_labels else "")
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_aspect("equal")
        if ticks is not None:
            ax.set_xticks(ticks); ax.set_yticks(ticks)
        else:
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MultipleLocator(tick_step) if tick_step
                                       else MaxNLocator(nbins=6))

    if like is not None:
        share_y = True                      # no room for tick labels between the panels
    if share_y:
        for ax in axes[:, 1:].flat:
            ax.set_ylabel("")
            if share_y is True:
                ax.tick_params(axis="y", labelleft=False)

    if frame:
        axes[0, 0].set_position(FRAME)
        _save(fig, path, dpi=300)
        return fig
    if like is not None:
        like.canvas.draw()
        width = like.get_figwidth()
        columns = [ax.get_position() for ax in like.axes if ax.get_label() != "<colorbar>"]
        if len(columns) != n:
            raise ValueError("like needs a figure with the same number of panels")
        side = (columns[0].x1 - columns[0].x0) * width           # inches
        bottom, top = 0.6, 0.4                                   # room for the labels and the title
        height = side + bottom + top
        fig.set_size_inches(width, height)
        for ax, column in zip(axes.flat, columns):
            ax.set_position([column.x0, bottom / height, side / width, side / height])
    else:
        plt.tight_layout()
    _save(fig, path, dpi=300, bbox_inches=_cropped(fig, extra_right))
    return fig


def diagram_grid(dgms, label, degrees=None, cols=10, size=1.5):
    """Persistence diagrams of all frames, one small panel per frame with common axes.

    dgms = {t: [h0, h1, ...]} or {t: diagram}; degrees are the homology degrees
    of the list entries (default 0, 1, ...).  Infinite points are drawn on the
    dotted line at the top.
    """
    times = list(dgms)
    lists = [d if isinstance(d, (list, tuple)) else [d] for d in dgms.values()]
    degrees = list(range(len(lists[0]))) if degrees is None else list(degrees)
    values = np.concatenate([d[np.isfinite(d)] for ds in lists for d in ds] or [np.array([0.0, 1.0])])
    lo, hi = min(0.0, values.min()), values.max()
    pad = 0.05 * (hi - lo)
    y_inf = hi + 2 * pad

    rows = -(-len(times) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, (0.9 * size + 0.2) * rows + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax, t, ds in zip(axes.flat, times, lists):
        ax.axline((0, 0), slope=1, color="k", linestyle="--", lw=0.6, zorder=0)
        ax.axhline(y_inf, color="gray", linestyle=":", lw=0.6, zorder=0)
        for degree, d in zip(degrees, ds):
            y = np.where(np.isinf(d[:, 1]), y_inf, d[:, 1])
            ax.scatter(d[:, 0], y, s=4, color=f"C{degree}", zorder=2)
        ax.set_title(f"t = {t}", fontsize=7, pad=2)
        ax.set_xlim(lo - pad, hi + 3 * pad); ax.set_ylim(lo - pad, hi + 3 * pad)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(times):]:
        ax.set_visible(False)

    shown = [k for k, degree in enumerate(degrees) if any(len(ds[k]) for ds in lists)]
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=4, color=f"C{degrees[k]}",
                          label=f"$H_{degrees[k]}$") for k in shown]
    ticks = [v for v in axes[0, 0].get_yticks() if lo - pad <= v <= hi + pad]
    axes[0, 0].set_yticks(ticks + [y_inf], [f"{v:g}" for v in ticks] + [r"$\infty$"])

    top = 1 - 0.4 / fig.get_figheight()                  # room for the title and the legend
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle(f"{label}: persistence diagrams (birth, death) of all frames", fontsize=10, y=1.0, va="top")
    fig.tight_layout(pad=0.4, h_pad=0.8, rect=(0, 0, 1, top))
    return fig


def decisive_bar(dgm, other):
    """The point of dgm in the most expensive pair of the bottleneck matching with other, or None."""
    d1, d2 = B.finite(dgm), B.finite(other)
    _, matching = persim.bottleneck(d1, d2, matching=True)
    matching = np.asarray(matching)
    i = int(matching[np.argmax(matching[:, 2]), 0])
    return None if i < 0 else tuple(d1[i])


def vr_hole(points, bar, tol=1e-6):
    """Boundary edges (n, 2, 2) of the hole that belongs to the H1 bar (birth, death).

    Values are edge lengths (EuclideanPH1).  In the Delaunay triangulation, the
    empty regions at scale r are the triangles connected through edges longer
    than r; a hole is a region that does not reach the outside.  The hole of the
    bar closes at `birth`; among several, the one filled closest to `death` is taken.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import Delaunay

    points = np.asarray(points, dtype=float)
    birth, death = bar
    tri = Delaunay(points)
    simplices, neighbors = tri.simplices, tri.neighbors
    corners = points[simplices]
    # edge k of a triangle is the one opposite to its vertex k, as in tri.neighbors
    length = np.stack([np.linalg.norm(corners[:, (k + 1) % 3] - corners[:, (k + 2) % 3], axis=1)
                       for k in range(3)], axis=1)

    def regions(r):
        """Region labels at scale r and the labels of the regions reaching the outside."""
        i, k = np.nonzero((length > r) & (neighbors >= 0))
        graph = coo_matrix((np.ones(len(i)), (i, neighbors[i, k])), shape=(len(simplices),) * 2)
        labels = connected_components(graph, directed=False)[1]
        return labels, np.unique(labels[np.any((length > r) & (neighbors < 0), axis=1)])

    before, _ = regions(birth - tol)
    labels, open_labels = regions(birth + tol)
    best = None
    for lab in np.setdiff1d(np.unique(labels), open_labels):
        region = labels == lab
        if np.sum(before == before[np.argmax(region)]) == region.sum():
            continue                                     # closed earlier
        filled = length[region].max(axis=1).max()        # scale of its last triangle
        if best is None or abs(filled - death) < best[0]:
            best = (abs(filled - death), region)
    if best is None:
        raise ValueError(f"no hole closes at the scale {birth}")
    region = best[1]
    i, k = np.nonzero(region[:, None] & ((neighbors < 0) | ~region[neighbors]))
    return np.stack([points[simplices[i, (k + 1) % 3]], points[simplices[i, (k + 2) % 3]]], axis=1)


def _sketch_hole(ax, edges, color="red", lw=1.8):
    """Mark a hole by a roughly drawn ellipse around its boundary edges (n, 2, 2)."""
    from matplotlib.patches import Ellipse
    pts = np.unique(np.asarray(edges, dtype=float).reshape(-1, 2), axis=0)
    centre = pts.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((pts - centre).T))
    # points spread evenly on an ellipse with semi-axis a have standard deviation a / sqrt(2)
    height, width = 2 * np.sqrt(2 * values)
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    mark = Ellipse(centre, width, height, angle=angle, fill=False, edgecolor=color, linewidth=lw,
                   zorder=6)                                    # above the points
    mark.set_sketch_params(scale=2.0, length=120.0, randomness=4.0)
    ax.add_patch(mark)


def pointcloud_panels(data, times, label, path, extent, point_size, ticks=None, extra_right=0.2,
                      outline=None):
    """Point clouds of the given frames next to each other.

    outline = {t: edges} marks a hole (see vr_hole) by an ellipse.
    """
    n = len(times)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 8), squeeze=False)
    for ax, t in zip(axes.flat, times):
        plot_point_cloud(data[t], f"{label}, t={t}", ax, extent, point_size=point_size,
                         point_color="black")
        if outline is not None and t in outline:
            _sketch_hole(ax, outline[t])
        if ticks is not None:
            ax.set_xticks(ticks); ax.set_yticks(ticks)
    for ax in axes[0, 1:]:
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=False)
    plt.tight_layout()
    _save(fig, path, dpi=300, bbox_inches=_cropped(fig, extra_right))
    return fig


def decisive_hole(density, dgm, other):
    """The hole of `density` that determines the bottleneck distance to `other`.

    dgm is the H1 diagram of the superlevel filtration (negated densities).
    Returns (a, (iy, ix)): the hole forms when the threshold falls to a, and
    (iy, ix) is its deepest pixel; None if the decisive pair has no point of dgm.
    """
    d1, d2 = B.finite(dgm), B.finite(other)
    _, matching = persim.bottleneck(d1, d2, matching=True)
    matching = np.asarray(matching)
    i = int(matching[np.argmax(matching[:, 2]), 0])
    if i < 0:
        return None
    birth, death = d1[i]
    return -birth, np.unravel_index(np.argmin(np.abs(density + death)), density.shape)


def hole_region(density, a, pixel, periodic=False):
    """Pixels of the hole containing `pixel` at threshold a.

    Connected component (8-connectivity) of density < a; periodic=True wraps around.
    """
    if not periodic:
        from scipy.ndimage import label
        labels, _ = label(density < a, structure=np.ones((3, 3), dtype=int))
        return labels == labels[pixel]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    mask = density < a
    ny, nx = mask.shape
    index = np.arange(ny * nx).reshape(ny, nx)
    rows, cols = [], []
    for shift in ((0, 1), (1, 0), (1, 1), (1, -1)):              # the four neighbours "ahead"
        joined = mask & np.roll(mask, (-shift[0], -shift[1]), axis=(0, 1))
        rows.append(index[joined])
        cols.append(np.roll(index, (-shift[0], -shift[1]), axis=(0, 1))[joined])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(ny * nx, ny * nx))
    labels = connected_components(graph, directed=False)[1].reshape(ny, nx)
    return mask & (labels == labels[pixel])


def _draw_outline(ax, density, a, pixel, extent, periodic=False, color="red", lw=1.5):
    """Contour line density = a, drawn only around the hole containing `pixel`."""
    region = hole_region(density, a, pixel, periodic)
    if periodic:
        near = region.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near |= np.roll(region, (dy, dx), axis=(0, 1))
    else:
        from scipy.ndimage import binary_dilation
        near = binary_dilation(region, structure=np.ones((3, 3), dtype=bool))
    # raise the values away from the hole, so that no other contour appears
    shown = np.where(near, density, density.max() + 1.0)
    ny, nx = density.shape
    pad = 1 if periodic else 0
    if periodic:
        shown = np.pad(shown, 1, mode="wrap")              # the contour reaches the image boundary
    x = extent[0] + (np.arange(-pad, nx + pad) + 0.5) * (extent[1] - extent[0]) / nx
    y = extent[2] + (np.arange(-pad, ny + pad) + 0.5) * (extent[3] - extent[2]) / ny
    ax.contour(x, y, shown, levels=[a], colors=color, linewidths=lw)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])


def matrix_panels(data, times, label, path, extent=None, vmin=None, vmax=None, colorbar=True,
                  frame=False, outline=None, periodic=False):
    """Densities of the given frames next to each other with a common colour scale.

    frame=True (single panel, no colour bar) uses the fixed rectangle FRAME.
    outline = (a, (iy, ix)) marks the hole containing that pixel, see decisive_hole.
    """
    n = len(times)
    if frame and (n != 1 or colorbar):
        raise ValueError("frame=True needs exactly one frame and colorbar=False")
    if frame:
        fig, axes = plt.subplots(1, 1, figsize=FRAME_FIGSIZE, squeeze=False)
    else:
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False, layout="constrained")
    if vmin is None:
        vmin = min(np.nanmin(data[t]) for t in times)
    if vmax is None:
        vmax = max(np.nanmax(data[t]) for t in times)
    for ax, t in zip(axes.flat, times):
        im = plot_single_matrix(data[t], f"{label}, t={t}", ax, vmin=vmin, vmax=vmax,
                                cmap="Blues_r")
        if extent is not None:
            im.set_extent(extent)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_xticks(np.arange(extent[0], extent[1] + 1, 1))
            ax.set_yticks(np.arange(extent[2], extent[3] + 1, 1))
            if outline is not None:
                _draw_outline(ax, data[t], outline[0], outline[1], extent, periodic)
    if colorbar:
        fig.colorbar(im, ax=axes.ravel().tolist(), label="", fraction=0.015, pad=0.01)
    if frame:
        axes[0, 0].set_position(FRAME)
    _save(fig, path, dpi=300)
    return fig


# --- Computation 2 ---
def vr_complex(points, r):
    """Edges and triangles of the Vietoris-Rips complex (distance <= r)."""
    tree = cKDTree(points)
    edges = np.array(sorted(tree.query_pairs(r)), dtype=int).reshape(-1, 2)
    nbrs = [set() for _ in range(len(points))]
    for i, j in edges:
        nbrs[i].add(j); nbrs[j].add(i)
    triangles = []
    for i, j in edges:                       # i < j
        for k in nbrs[i] & nbrs[j]:
            if k > j:                        # every triangle only once
                triangles.append((i, j, k))
    return edges, np.array(triangles, dtype=int).reshape(-1, 3)


def _draw_vr(ax, points, eps, label, t, extent, show_complex=True):
    plot_point_cloud(points, f"{label}, t={t}", ax, extent, point_size=0.2, point_color="black")
    if show_complex:
        edges, tris = vr_complex(points, 2 * eps)       # balls intersect <=> distance <= 2 eps
        if len(tris):
            ax.add_collection(PolyCollection(points[tris], facecolor="#9ecae1",
                                             edgecolor="none", alpha=1, zorder=0.6))
        if len(edges):
            ax.add_collection(LineCollection(points[edges], colors="#1f77b4",
                                             linewidths=0.3, alpha=1, zorder=0.8))
    ax.add_collection(PatchCollection([Circle((x, y), eps) for x, y in points],
                                      facecolor="grey", edgecolor="none", alpha=0.1, zorder=0.5))
    ticks = [-1, -0.5, 0, 0.5, 1]
    ax.set_xticks(ticks); ax.set_yticks(ticks)


def vr_panels(data, times, eps, label, path, extent):
    """Point clouds with their eps-balls and the complex VR(X_t, eps)."""
    n = len(times)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 8), squeeze=False)
    for ax, t in zip(axes.flat, times):
        _draw_vr(ax, np.asarray(data[t]), eps, label, t, extent)
        if ax is not axes.flat[0]:
            ax.tick_params(labelleft=False)
    plt.tight_layout()
    _save(fig, path, dpi=300, bbox_inches=_cropped(fig, 0.3))
    return fig


def vr_single(data, t, eps, label, path, extent, show_complex=False):
    """One point cloud with its eps-balls (and optionally the VR complex)."""
    fig, ax = plt.subplots(figsize=(5, 5))
    _draw_vr(ax, np.asarray(data[t]), eps, label, t, extent, show_complex)
    plt.tight_layout()
    _save(fig, path, dpi=600, bbox_inches=_cropped(fig, 0.3))
    return fig


def binary_panels(density, times, threshold, label, path, ring=False):
    """Frames of the binary video: black = density above the threshold."""
    n = len(times)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False, layout="constrained")
    for ax, t in zip(axes.flat, times):
        black = binarize(density[t:t + 1], threshold, ring=ring)[0] == 0
        ax.imshow(black.astype(int), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest",
                  origin="lower")
        ax.set_title(f"{label}, t={t}")
        ax.set_xticks([]); ax.set_yticks([])
    _save(fig, path, dpi=300)
    return fig


def binary_single(density, t, threshold, label, path, extent, view):
    """One frame of the binary video; extent is the grid domain, view the plotted range."""
    fig, ax = plt.subplots(figsize=(5, 5))
    black = binarize(density[t:t + 1], threshold)[0] == 0
    ax.imshow(black.astype(int), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest",
              origin="lower", extent=extent)
    ax.set_xlim(view[0], view[1]); ax.set_ylim(view[2], view[3])
    ticks = [-1, -0.5, 0, 0.5, 1]
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_title(f"{label}, t={t}")
    plt.tight_layout()
    _save(fig, path, dpi=600, bbox_inches=_cropped(fig, 0.3))
    return fig


TEX = {"text.usetex": True, "font.family": "serif"}     # needs a LaTeX installation


def barcode_figure(dgms, duration, path, tex=False):
    """Barcode of a zigzag diagram [h0, h1]; empty degrees are left out."""
    with plt.rc_context(TEX if tex else {}):
        fig, ax = plt.subplots(figsize=(20, 5), layout="constrained")
        plot_barcode(arrs=dgms, duration=duration, ax=ax, loc_legend="upper right")
        _save(fig, path, dpi=300)
    return fig


def zigzag_matching(a, b, dim, path):
    """Two zigzag diagrams with the optimal matching and the bottleneck distance."""
    fig, ax = plt.subplots(figsize=(6, 6))
    a, b = B.finite(a), B.finite(b)
    if len(a) and len(b):
        dist, matching = persim.bottleneck(a, b, matching=True)
        persim.bottleneck_matching(a, b, matching, labels=["ABM", "MFL"], ax=ax)
    else:
        dist = B.bottleneck(a, b)
        if len(a) or len(b):
            persim.plot_diagrams([a, b], labels=["ABM", "MFL"], ax=ax)
    ax.set_xlabel("Birth"); ax.set_ylabel("Death")
    ax.set_title(f"H{dim}: Bottleneck = {dist:.4f}")
    plt.tight_layout()
    _save(fig, path, dpi=300)
    return fig


def betti_figure(dgm, dgm_filtered, duration, path, dim=1, tex=False):
    """Betti number over time, for all bars and for the filtered barcode."""
    with plt.rc_context(TEX if tex else {}):
        return _betti_figure(dgm, dgm_filtered, duration, path, dim)


def _betti_figure(dgm, dgm_filtered, duration, path, dim):
    t = np.arange(duration)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, betti_numbers(dgm, duration), label="unfiltered", color="#ffd092")
    ax.plot(t, betti_numbers(dgm_filtered, duration), label="filtered", color="tab:orange")
    ax.set_xlabel("time step")
    ax.set_ylabel(rf"$\beta_{dim}$")
    ax.set_xlim(0, duration - 1)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.legend(loc="upper right")

    # centre the axes: same margin on the right as the labels need on the left
    fig.set_layout_engine("none")
    fig.canvas.draw()
    tight = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    pos = ax.get_position()
    left = pos.x0 - tight.x0 + 0.01
    bottom = pos.y0 - tight.y0 + 0.01
    top = max(tight.y1 - pos.y1, 0) + 0.01
    ax.set_position([left, bottom, 1 - 2 * left, 1 - bottom - top])
    _save(fig, path, dpi=300)
    return fig
