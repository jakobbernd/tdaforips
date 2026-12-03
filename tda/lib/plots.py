"""Basic plots used by figures.py."""

import matplotlib.pyplot as plt
import numpy as np


def plot_single_matrix(data, title, ax, vmin=None, vmax=None, cmap="viridis"):
    """Draw a 2D array (row 0 at the bottom) into ax; returns the image."""
    im = ax.imshow(np.asarray(data, dtype=float), origin="lower", cmap=cmap, aspect="auto",
                   vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=12)
    return im


def plot_point_cloud(points, title, ax, extent, point_size=5.0, point_color="blue"):
    """Scatter plot of a point cloud (N, 2) in the range extent = (xmin, xmax, ymin, ymax)."""
    points = np.asarray(points)
    ax.scatter(points[:, 0], points[:, 1], s=point_size, zorder=5, color=point_color)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_title(title)
    return ax


def plot_barcode(arrs, duration, labels=("$H_0$", "$H_1$"), ax=None, loc_legend="lower right"):
    """Barcode of the diagrams [h0, h1, ...]; infinite bars end at the last frame."""
    colors = ["#1f77b4", "#fe7f10", "#2ca02c"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.get_figure()

    y = 0
    for dim, a in enumerate(arrs):
        if len(a) == 0:
            continue
        a = a[np.argsort(a[:, 0] - a[:, 1])]          # longest first
        for b, d in a:
            d = duration - 1 if np.isinf(d) else d
            ax.plot([b, d], [y, y], color=colors[dim % len(colors)], lw=3)
            y += 1
        y += 3

    ax.set_xlim(0, duration - 1)
    ax.set_yticks([])
    ax.set_xlabel("Time step")
    handles = [plt.Line2D([0], [0], color=colors[i % len(colors)], lw=4, label=label)
               for i, label in enumerate(labels) if i < len(arrs) and len(arrs[i])]
    ax.legend(handles=handles, loc=loc_legend)
    return fig, ax
