"""Settings of the two examples.

Example 1  "coarsening"  clusters on the circle, N = 120, 1001 frames
Example 2  "formation"   pattern formation in [0, 8]^2, N = 38400, 40 frames

Data in data/<example>/:
    point clouds  (T, N, 2), [..., 0] = x, [..., 1] = y
    densities     (T, ny, nx), dens[t][iy, ix], row 0 = lower edge
"""

import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
RESULTS = ROOT / "results"

# Figures go to the thesis folder if it exists, else to tda/media.
# Override with the environment variable TDA_MEDIA_DIR.
_THESIS = ROOT.parent / "latex" / "media" / "experiments"
MEDIA = Path(os.environ.get("TDA_MEDIA_DIR", _THESIS if _THESIS.is_dir() else ROOT / "media"))

coarsening = SimpleNamespace(
    name="coarsening",
    data=DATA / "coarsening",
    media=MEDIA / "exp_A",                       # folders 1a, 1b, 3a (= 2A), 3b (= 2B)
    point_extent=(-1.1, 1.1, -1.1, 1.1),         # plot range of the point clouds
    density_extent=(-1.35, 1.35, -1.35, 1.35),   # domain of the density grid
    mass=1000,                                   # common mass of the densities
    kde_sigma=0.012,                             # bandwidth of the KDE and of the MFL smoothing, on [0, 1)
    lift_sigma=0.02,                             # radial width of the lift to the plane
    # Computation 1
    periodic=False,                              # [B] the circle is embedded in the plane
    frames=range(0, 1001, 10),
    highlight=[0, 40, 70, 460, 590],             # frames shown in the figures
    # Computation 2
    eps=0.2,                                     # [A] radius of the VR complex
    eps_max=0.5,                                 # [A] upper end of the eps slider
    threshold=0.6,                               # [B] threshold a of the binary video
    min_persistence=3,                           # [B] shorter bars are dropped
    ring=False,                                  # [B] white border around the frames
    drop_ambient=True,                           # [B] drop the bar of the background component
    zigzag_dim=0,                                # homology degree shown in the figures
)

formation = SimpleNamespace(
    name="formation",
    data=DATA / "formation",
    media=MEDIA / "exp_B",
    point_extent=(0, 8, 0, 8),
    density_extent=(0, 8, 0, 8),
    mass=10000,
    kde_sigma=0.2,                               # bandwidth: two pixels
    periodic=True,                               # [1B] torus
    frames=range(0, 40),
    highlight=[0, 10, 20, 30],
    ph1_min_persistence=0.05,                    # [1A] points closer to the diagonal are dropped
    eps=0.05,                                    # [2A] runs out of memory
    eps_max=0.25,
    threshold=0.75,
    min_persistence=3,
    ring=True,
    drop_ambient=True,                           # the ring is not a hole
    zigzag_dim=1,
)

EXAMPLES = {"coarsening": coarsening, "formation": formation}
