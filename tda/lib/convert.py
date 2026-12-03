"""Preprocessing: conversion between the two data formats.

point cloud -> density   KDE with a fixed bandwidth
density -> point cloud   snapshot sampling (frame by frame) or trajectory
                         sampling (points keep their identity)

Example 1 lives on the circle [0, 1) / ~, embedded as the unit circle;
Example 2 in the box [0, L]^2.
"""

import numpy as np


# --- point cloud -> density ---
def kde_plane(points_seq, bounds, grid_size, sigma, periodic=True):
    """Gaussian KDE of a point cloud (T, N, 2) on a grid; returns (T, ny, nx).

    bounds = (xmin, xmax, ymin, ymax), grid_size = (nx, ny), sigma in data units.
    periodic=True: distances on the torus; the integral over the box is 1.
    """
    xmin, xmax, ymin, ymax = bounds
    nx, ny = grid_size
    Lx, Ly = xmax - xmin, ymax - ymin
    xc = xmin + (np.arange(nx) + 0.5) * Lx / nx          # pixel centres
    yc = ymin + (np.arange(ny) + 0.5) * Ly / ny

    out = np.zeros((len(points_seq), ny, nx))
    for t, points in enumerate(points_seq):
        dx = xc[:, None] - points[None, :, 0]            # (nx, N)
        dy = yc[:, None] - points[None, :, 1]            # (ny, N)
        if periodic:
            dx = (dx + Lx / 2) % Lx - Lx / 2
            dy = (dy + Ly / 2) % Ly - Ly / 2
        # separable kernel: K(x, y) = Kx(x) Ky(y)
        kx = np.exp(-0.5 * (dx / sigma) ** 2)
        ky = np.exp(-0.5 * (dy / sigma) ** 2)
        out[t] = (ky @ kx.T) / (len(points) * 2.0 * np.pi * sigma**2)
    return out


def smooth_plane(density, sigma, pixel, periodic=True):
    """Convolve every frame of (T, ny, nx) with the kernel of kde_plane.

    The KDE estimates K_sigma * rho, so the MFL solution is smoothed with the
    same kernel.  pixel is the cell width in data units.
    """
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.asarray(density, dtype=float), sigma=(0, sigma / pixel, sigma / pixel),
                           mode="wrap" if periodic else "constant")


def lift_circle(rho, M=320, L=1.35, r0=1.0, sigma_r=0.02):
    """Lift a density on the circle, (T, N) on [0, 1), to (T, M, M) on [-L, L]^2.

    f(r cos 2 pi theta, r sin 2 pi theta) = rho(theta) g(r) with a Gaussian g of
    width sigma_r around r0; rho is interpolated linearly (as in convert.jl).
    """
    nt, N = rho.shape

    # cell centres as in Julia, with periodic padding
    x_grid = (np.arange(N) + 0.5) / N
    x_pad = np.concatenate(([x_grid[-1] - 1.0], x_grid, [x_grid[0] + 1.0]))

    # grid as range(-L, L, M) in Julia
    xi = np.linspace(-L, L, M)
    X, Y = np.meshgrid(xi, xi, indexing="xy")
    R = np.hypot(X, Y)
    Theta = np.mod(np.arctan2(Y, X) / (2 * np.pi), 1.0)
    g = np.exp(-(R - r0)**2 / (2 * sigma_r**2)) / (np.sqrt(2 * np.pi) * sigma_r)

    out = np.empty((nt, M, M), dtype=np.float32)
    for t in range(nt):
        rho_pad = np.concatenate(([rho[t, -1]], rho[t], [rho[t, 0]]))
        out[t] = np.interp(Theta, x_pad, rho_pad) * g
    return out


def kde_circle(positions, N, sigma):
    """Gaussian KDE of particles on the circle; positions (T, J) in [0, 1), returns (T, N)."""
    nt, J = positions.shape
    x_grid = (np.arange(N) + 0.5) / N
    out = np.empty((nt, N))
    for t in range(nt):
        u = np.mod(positions[t], 1.0)
        d = x_grid[:, None] - u[None, :]
        d -= np.round(d)                                    # periodic distance
        out[t] = np.exp(-d**2 / (2 * sigma**2)).sum(axis=1) / (J * np.sqrt(2 * np.pi) * sigma)
    return out


def smooth_circle(density, sigma):
    """Convolve a density on the circle (T, N) with the kernel of kde_circle."""
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(density, dtype=float), sigma * density.shape[1],
                             axis=1, mode="wrap")


# --- density -> point cloud ---
def sample_snapshot_plane(density, num_particles, L, seed=None):
    """Snapshot sampling in the box: independent points per frame, (T, num_particles, 2).

    density[t][iy, ix] belongs to the cell [ix dx, (ix + 1) dx] x [iy dy, (iy + 1) dy].
    """
    rng = np.random.default_rng(seed)
    T, ny, nx = density.shape
    dx, dy = L / nx, L / ny
    out = np.zeros((T, num_particles, 2), dtype=np.float32)
    for t in range(T):
        flat = np.clip(density[t], a_min=0, a_max=None).ravel()
        cells = rng.choice(flat.size, size=num_particles, p=flat / flat.sum(), replace=True)
        iy, ix = np.unravel_index(cells, (ny, nx))
        # uniform within the cell
        out[t, :, 0] = (ix + rng.uniform(0.0, 1.0, num_particles)) * dx
        out[t, :, 1] = (iy + rng.uniform(0.0, 1.0, num_particles)) * dy
    return out


def sample_snapshot_circle(density, num_particles, seed=None, radius=1.0):
    """Snapshot sampling on the circle: independent points per frame, (T, num_particles, 2).

    density has shape (T, N); cell n covers [n / N, (n + 1) / N).
    """
    rng = np.random.default_rng(seed)
    T, N = density.shape
    out = np.zeros((T, num_particles, 2), dtype=np.float32)
    for t in range(T):
        rho = np.clip(density[t], a_min=0, a_max=None)
        cells = rng.choice(N, size=num_particles, p=rho / rho.sum(), replace=True)
        theta = 2.0 * np.pi * (cells + rng.uniform(0.0, 1.0, num_particles)) / N
        out[t, :, 0] = radius * np.cos(theta)
        out[t, :, 1] = radius * np.sin(theta)
    return out


def sample_trajectory_circle(density, num_particles, radius=1.0):
    """Trajectory sampling on the circle: the points keep their identity.

    Point i sits at the quantile F_t^{-1}((i + 0.5) / num_particles) of the density
    at time t.  density has shape (T, N); returns (T, num_particles, 2).
    """
    rho = np.asarray(density, dtype=float)
    nt, N = rho.shape
    mass = rho / rho.sum(axis=1, keepdims=True)

    # CDF at the cell edges: F[t, 0] = 0, F[t, N] = 1
    F = np.zeros((nt, N + 1))
    np.cumsum(mass, axis=1, out=F[:, 1:])
    edges = np.linspace(0.0, 1.0, N + 1)

    u = (np.arange(num_particles) + 0.5) / num_particles
    X = np.empty((nt, num_particles))
    for t in range(nt):
        X[t] = np.interp(u, F[t], edges)

    theta = 2.0 * np.pi * X
    return np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=-1)
