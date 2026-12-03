"""Bottleneck distance between persistence diagrams (persim)."""

import numpy as np
import persim


def finite(dgm):
    """Remove the points with infinite death."""
    return dgm[np.all(np.isfinite(dgm), axis=1)]


def bottleneck(d1, d2):
    """Bottleneck distance of two diagrams without infinite points."""
    if len(d1) == 0 and len(d2) == 0:
        return 0.0
    if len(d1) == 0 or len(d2) == 0:
        d = d1 if len(d1) else d2
        return float(np.max(d[:, 1] - d[:, 0]) / 2)
    return float(persim.bottleneck(d1, d2))


def bottleneck_with_inf(d1, d2):
    """(total, finite part, infinite part); infinite points are matched only to each other."""
    inf1, inf2 = np.isinf(d1[:, 1]), np.isinf(d2[:, 1])
    b1, b2 = np.sort(d1[inf1, 0]), np.sort(d2[inf2, 0])
    d_fin = bottleneck(d1[~inf1], d2[~inf2])
    if len(b1) != len(b2):
        return np.inf, d_fin, np.inf
    d_inf = float(np.max(np.abs(b1 - b2))) if len(b1) else 0.0
    return max(d_fin, d_inf), d_fin, d_inf


def distance(d1, d2, include_inf=False):
    """Bottleneck distance; infinite points are ignored unless include_inf is set."""
    if include_inf:
        return bottleneck_with_inf(d1, d2)[0]
    return bottleneck(finite(d1), finite(d2))


def series(dgms_abm, dgms_mfl, include_inf=False):
    """(times, distances) over the common frames of two dicts {t: diagram}."""
    times = sorted(set(dgms_abm) & set(dgms_mfl))
    return times, [distance(dgms_abm[t], dgms_mfl[t], include_inf) for t in times]
