"""Cubical persistence with FlashCubical"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # tda/

from lib.standard import persistence_to_arrays                    # noqa: E402


def flashcubical_diagrams(image, superlevel=False):
    """[h0, h1] of the cubical V-filtration of a 2D array.

    superlevel: sublevel filtration of -image; the diagram holds negated values.
    """
    import flash_cubical as fc
    return persistence_to_arrays(fc.compute(-image if superlevel else image))
