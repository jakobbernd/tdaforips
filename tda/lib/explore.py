"""Sliders for choosing the scale parameter by eye (Jupyter widgets).

radius(...)      [A] frame t and radius eps; shows the eps-balls
threshold(...)   [B] frame t and threshold a; shows density and binary image

Both do nothing if the environment variable TDA_NO_WIDGETS is set.
"""

import os

import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

from .zigzag import binarize

PANEL = 5.0        # panel side in inches


def _panels(n, rows=1):
    """Figure with rows x n square panels of fixed size."""
    gap, top = 0.6, 0.45
    width, height = n * PANEL + (n + 1) * gap, rows * (PANEL + top) + gap
    fig = plt.figure(figsize=(width, height))
    axes = [[fig.add_axes([(gap + j * (PANEL + gap)) / width,
                           (gap + (rows - 1 - i) * (PANEL + top)) / height,
                           PANEL / width, PANEL / height]) for j in range(n)] for i in range(rows)]
    return fig, axes


def draw_radius(clouds, extent, t, eps):
    """The eps-balls around the points of frame t, one panel per point cloud."""
    fig, axes = _panels(len(clouds))
    diameter = 2 * eps / (extent[1] - extent[0]) * PANEL * 72          # in points
    for ax, (label, points) in zip(axes[0], clouds.items()):
        x, y = points[t][:, 0], points[t][:, 1]
        if eps > 0:
            ax.scatter(x, y, s=diameter**2, color="grey", alpha=0.15, linewidths=0, zorder=1)
        ax.scatter(x, y, s=0.3 if len(x) > 2000 else 3, color="black", linewidths=0, zorder=2)
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.set_title(f"{label}, t={t}, eps={eps:.3g}")
    return fig


def draw_threshold(densities, t, a, ring=False):
    """Density (top) and binary image (bottom) of frame t; black = density > a."""
    fig, axes = _panels(len(densities), rows=2)
    vmin = min(d[t].min() for d in densities.values())
    vmax = max(d[t].max() for d in densities.values())
    for j, (label, density) in enumerate(densities.items()):
        ax = axes[0][j]
        ax.imshow(density[t], origin="lower", cmap="Blues_r", vmin=vmin, vmax=vmax)
        if vmin < a < vmax:
            ax.contour(density[t], levels=[a], colors="red", linewidths=0.6)
        ax.set_title(f"{label}, t={t} (red: level a)")
        black = binarize(density[t:t + 1], a, ring=ring)[0] == 0
        ax = axes[1][j]
        ax.imshow(black.astype(int), origin="lower", cmap="gray_r", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_title(f"a={a:.3g}: {100 * (density[t] <= a).mean():.1f}% of the pixels white")
        for ax in (axes[0][j], axes[1][j]):
            ax.set_xticks([]); ax.set_yticks([])
    return fig


def _interact(draw, t_max, slider):
    # no sliders without a user interface (nbconvert)
    if os.environ.get("TDA_NO_WIDGETS"):
        return
    time = ipw.IntSlider(value=0, min=0, max=t_max, step=1, description="t",
                         continuous_update=False, layout=ipw.Layout(width="600px"))
    out = ipw.interactive_output(lambda t, value: (draw(t, value), plt.show()),
                                 {"t": time, "value": slider})
    display(ipw.VBox([time, slider]), out)


def radius(clouds, extent, eps, eps_max):
    """Sliders for t and eps; clouds = {label: point cloud (T, N, 2)}.

    Two balls intersect iff VR(X_t, eps) contains the edge; Ripser reports it at 2 eps.
    """
    slider = ipw.FloatSlider(value=eps, min=0.0, max=eps_max, step=eps_max / 200,
                             description="eps", readout_format=".3f", continuous_update=False,
                             layout=ipw.Layout(width="600px"))
    _interact(lambda t, value: draw_radius(clouds, extent, t, value),
              min(len(c) for c in clouds.values()) - 1, slider)


def threshold(densities, a, ring=False):
    """Sliders for t and a; densities = {label: density (T, ny, nx)}, same mass.

    ring=True shows the white border used for ZigVid.
    """
    a_max = float(max(d.max() for d in densities.values()))
    slider = ipw.FloatSlider(value=a, min=0.0, max=a_max, step=a_max / 400,
                             description="a", readout_format=".3f", continuous_update=False,
                             layout=ipw.Layout(width="600px"))
    _interact(lambda t, value: draw_threshold(densities, t, value, ring=ring),
              min(len(d) for d in densities.values()) - 1, slider)
