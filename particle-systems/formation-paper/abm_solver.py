#!/usr/bin/env python3
"""ABM solver (Euler-Maruyama) for the model of

    R. Grossmann, P. Romanczuk, M. Baer, L. Schimansky-Geier, "Pattern formation
    in active particle systems due to competing alignment interactions",
    EPJ ST 224, 1325 (2015); arXiv:1504.03034

Eq. (1)-(4) in natural units (v = 1, anti-alignment range 1).

Output:
    positions.npy    (n_frames, N, 2)
    angles.npy       (n_frames, N)
    frame_times.npy  (n_frames,)
    meta.json        parameters
"""


from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, asdict

import numpy as np

try:
    from numba import njit, prange
except ImportError as exc:                             
    raise ImportError(
        "abm_solver.py requires numba (no fallback to pure Python/numpy "
        "Installation:  pip install numba") from exc
# --- parameters ---
R_CUT = 1.0          # interaction range (= anti-alignment radius)

@dataclass
class Params:
    """Model and integration parameters; defaults as in Section 3 of the paper."""
    L: float = 20.0             # side of the periodic box
    rho0: float = 150.0         # mean density -> N = round(rho0 L^2)
    N: int = 0                  # 0: from rho0 and L

    mu_plus: float = 3.2        # alignment strength
    mu_minus: float = 0.032     # anti-alignment strength
    xi_a: float = 0.2           # alignment radius
    xi_r: float = 0.1           # repulsion radius
    kappa_0: float = 10.0       # repulsion strength
    D_phi: float = 1.0          # angular noise

    dt: float = 5e-3            # time step (paper: dt <= 5e-3)
    seed: int = 12345

    cell_subdiv: int = 2        # cells per R_CUT

    def __post_init__(self):
        if self.N in (0, None):
            self.N = int(round(self.rho0 * self.L ** 2))
        else:
            self.rho0 = self.N / self.L ** 2
        if self.cell_subdiv < 1:
            raise ValueError("cell_subdiv >= 1 required.")
        if self.L < 3.0 * R_CUT:
            raise ValueError(
                f"L = {self.L} too small: the cell list requires "
                f"L >= {3*R_CUT} (minimum box for the range R_CUT).")
        if not 0.0 < self.xi_a < 1.0:
            raise ValueError("xi_a must be in (0, 1).")
        if not 0.0 <= self.xi_r:
            raise ValueError("xi_r >= 0 required.")

    @property
    def n_cells(self) -> int:
        """Cells per direction."""
        return int(math.floor(self.L * self.cell_subdiv / R_CUT))

    @property
    def stencil(self) -> int:
        """Half width of the cell stencil that contains all pairs with r < R_CUT."""
        return int(math.ceil(R_CUT * self.n_cells / self.L))
    


# --- pair sum (exact; the cell list only skips pairs with r >= 1) ---
@njit(cache=True)
def _build_cells(x, y, L, nc, cell_start, cell_items, counts):
    """Counting sort of the particles into nc x nc cells."""
    N = x.shape[0]
    ncell = nc * nc
    for c in range(ncell):
        counts[c] = 0

    inv = nc / L
    for i in range(N):
        ix = int(x[i] * inv)
        iy = int(y[i] * inv)
        if ix < 0:
            ix = 0
        elif ix >= nc:
            ix = nc - 1
        if iy < 0:
            iy = 0
        elif iy >= nc:
            iy = nc - 1
        counts[iy * nc + ix] += 1

    s = 0
    for c in range(ncell):
        cell_start[c] = s
        s += counts[c]
        counts[c] = 0
    cell_start[ncell] = s

    for i in range(N):
        ix = int(x[i] * inv)
        iy = int(y[i] * inv)
        if ix < 0:
            ix = 0
        elif ix >= nc:
            ix = nc - 1
        if iy < 0:
            iy = 0
        elif iy >= nc:
            iy = nc - 1
        c = iy * nc + ix
        cell_items[cell_start[c] + counts[c]] = i
        counts[c] += 1


@njit(cache=True)
def _gather(cell_items, cell_start, nc, x, y, cphi, sphi,
            xs, ys, cs, ss, cell_of):
    """Cell-sorted copies."""
    for c in range(nc * nc):
        for k in range(cell_start[c], cell_start[c + 1]):
            cell_of[k] = c
    for k in range(cell_items.shape[0]):
        i = cell_items[k]
        xs[k] = x[i]
        ys[k] = y[i]
        cs[k] = cphi[i]
        ss[k] = sphi[i]


@njit(parallel=True, cache=True)
def _torque(xs, ys, cs, ss, L, nc, ns, cell_start, cell_of, F_s,
            kappa_0, xi_r, mu_plus, mu_minus, xi_a):
    """F_i = sum_{j != i} [ kappa(r) sin(phi_i - alpha_ji) + mu(r) sin(phi_j - phi_i) ].

    Uses sin(phi_i - alpha_ji) = (sin phi_i * dx - cos phi_i * dy) / r.
    All arrays are cell-sorted.
    """
    N = xs.shape[0]
    half = 0.5 * L
    xi_a2 = xi_a * xi_a
    xi_r2 = xi_r * xi_r
    inv_xi_a2 = 1.0 / xi_a2
    inv_out = 4.0 / (1.0 - xi_a) ** 2

    for k in prange(N):
        xi = xs[k]
        yi = ys[k]
        ci = cs[k]
        si = ss[k]
        c0 = cell_of[k]
        ix = c0 % nc
        iy = c0 // nc

        acc = 0.0
        for dy_c in range(-ns, ns + 1):
            jy = iy + dy_c
            if jy < 0:
                jy += nc
            elif jy >= nc:
                jy -= nc
            for dx_c in range(-ns, ns + 1):
                jx = ix + dx_c
                if jx < 0:
                    jx += nc
                elif jx >= nc:
                    jx -= nc
                c = jy * nc + jx
                for m in range(cell_start[c], cell_start[c + 1]):
                    if m == k:
                        continue
                    dx = xs[m] - xi
                    dy = ys[m] - yi
                    if dx > half:
                        dx -= L
                    elif dx < -half:
                        dx += L
                    if dy > half:
                        dy -= L
                    elif dy < -half:
                        dy += L
                    r2 = dx * dx + dy * dy
                    if r2 >= 1.0:          # no interaction beyond r = 1
                        continue

                    # alignment (r <= xi_a) / anti-alignment (xi_a < r < 1)
                    if r2 <= xi_a2:
                        mu = mu_plus * (1.0 - r2 * inv_xi_a2)
                    else:
                        r = math.sqrt(r2)
                        mu = -mu_minus * inv_out * (r - xi_a) * (1.0 - r)
                    if mu != 0.0:
                        acc += mu * (ss[m] * ci - cs[m] * si)

                    # soft-core repulsion (r < xi_r)
                    if r2 < xi_r2 and r2 > 0.0:
                        acc += kappa_0 * (si * dx - ci * dy) / math.sqrt(r2)
        F_s[k] = acc

# --- time step ---
@njit(cache=True)
def _advance(x, y, phi, F, noise, dt, sq2Ddt, L):
    """One Euler-Maruyama step."""
    N = x.shape[0]
    for i in range(N):
        c = math.cos(phi[i])
        s = math.sin(phi[i])
        xn = x[i] + dt * c
        yn = y[i] + dt * s
        # periodic boundary
        if xn >= L:
            xn -= L
        elif xn < 0.0:
            xn += L
        if yn >= L:
            yn -= L
        elif yn < 0.0:
            yn += L
        x[i] = xn
        y[i] = yn
        phi[i] = phi[i] + dt * F[i] + sq2Ddt * noise[i]


# --- order parameters (Eq. 5) ---
def order_parameters(phi):
    """Phi_p = |<e^{i phi}>|,  Phi_n = |<e^{2 i phi}>|  (Eq. 5)."""
    phi = np.asarray(phi, dtype=float)
    if phi.ndim == 1:
        return (abs(np.mean(np.exp(1j * phi))),
                abs(np.mean(np.exp(2j * phi))))
    Pp = np.abs(np.mean(np.exp(1j * phi), axis=-1))
    Pn = np.abs(np.mean(np.exp(2j * phi), axis=-1))
    return Pp, Pn


def _fmt_eta(seconds):
    """Seconds as h:mm:ss."""
    if not math.isfinite(seconds) or seconds < 0.0:
        return "--:--:--"
    s = int(round(seconds))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


# --- simulation ---
class Simulation:
    """State and time integration."""

    def __init__(self, params: Params, out_dir=None, save_angles=True,
                 dtype=np.float32):
        self.p = params
        self.out_dir = str(out_dir) if out_dir is not None else None
        self.save_angles = bool(save_angles)
        self.out_dtype = np.dtype(dtype)

        N = params.N
        self.rng = np.random.default_rng(params.seed)
        # disordered, homogeneous initial state (Section 3)
        self.x = self.rng.random(N) * params.L
        self.y = self.rng.random(N) * params.L
        self.phi = self.rng.random(N) * (2.0 * math.pi)

        self.step = 0
        self.t = 0.0

        nc = params.n_cells
        if nc < 2 * params.stencil + 1:
            raise ValueError("Box too small for the cell list "
                             f"(n_cells={nc}, stencil={params.stencil}).")
        self._cell_start = np.empty(nc * nc + 1, dtype=np.int64)
        self._cell_items = np.empty(N, dtype=np.int64)
        self._cell_of = np.empty(N, dtype=np.int64)
        self._counts = np.empty(nc * nc, dtype=np.int64)
        self._F = np.empty(N)
        self._Fs = np.empty(N)
        self._noise = np.empty(N)
        self._cphi = np.empty(N)
        self._sphi = np.empty(N)
        self._xs = np.empty(N)
        self._ys = np.empty(N)
        self._cs = np.empty(N)
        self._ss = np.empty(N)

    def torque(self) -> np.ndarray:
        """Compute the torques F[i]."""
        p = self.p
        nc = p.n_cells
        _build_cells(self.x, self.y, p.L, nc,
                     self._cell_start, self._cell_items, self._counts)
        np.cos(self.phi, out=self._cphi)
        np.sin(self.phi, out=self._sphi)
        _gather(self._cell_items, self._cell_start, nc, self.x, self.y,
                self._cphi, self._sphi, self._xs, self._ys, self._cs,
                self._ss, self._cell_of)
        _torque(self._xs, self._ys, self._cs, self._ss, p.L, nc, p.stencil,
                self._cell_start, self._cell_of, self._Fs,
                p.kappa_0, p.xi_r, p.mu_plus, p.mu_minus, p.xi_a)
        self._F[self._cell_items] = self._Fs
        return self._F

    def _one_step(self):
        p = self.p
        self.torque()
        self.rng.standard_normal(p.N, dtype=np.float64, out=self._noise)
        _advance(self.x, self.y, self.phi, self._F, self._noise,
                 p.dt, math.sqrt(2.0 * p.D_phi * p.dt), p.L)
        self.step += 1
        self.t = self.step * p.dt

    def order_parameters(self):
        """(Phi_p, Phi_n) according to Eq. (5)."""
        return order_parameters(self.phi)

    def _open_outputs(self, n_frames):
        """Create the .npy files in full size (open_memmap)."""
        os.makedirs(self.out_dir, exist_ok=True)
        N = self.p.N
        out = {"pos": np.lib.format.open_memmap(
                   os.path.join(self.out_dir, "positions.npy"), mode="w+",
                   dtype=self.out_dtype, shape=(n_frames, N, 2))}
        if self.save_angles:
            out["ang"] = np.lib.format.open_memmap(
                os.path.join(self.out_dir, "angles.npy"), mode="w+",
                dtype=self.out_dtype, shape=(n_frames, N))
        return out

    def _record(self, out, idx):
        out["pos"][idx, :, 0] = self.x
        out["pos"][idx, :, 1] = self.y
        if self.save_angles:
            out["ang"][idx] = self.phi

    def _write_meta(self, meta):
        with open(os.path.join(self.out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def run(self, T=None, n_steps=None, save_dt=0.5, print_every=100,
            record=True):
        """Integrate for T time units (or n_steps steps).

        Frames are saved at t = 0, save_dt, ..., T.
        """
        p = self.p
        if n_steps is None:
            if T is None:
                raise ValueError("Specify T or n_steps.")
            n_steps = int(round(T / p.dt))
        n_steps = int(n_steps)
        T = n_steps * p.dt

        save_every = int(round(save_dt / p.dt))
        if save_every < 1 or abs(save_every * p.dt - save_dt) > 1e-9:
            raise ValueError(
                f"save_dt = {save_dt} is not an integer multiple of "
                f"dt = {p.dt}; closest would be {max(1, save_every)*p.dt:g}.")
        if n_steps % save_every:
            raise ValueError(
                f"n_steps = {n_steps} is not a multiple of save_every = "
                f"{save_every} (T/dt must end on the frame grid).")
        n_frames = int(round(T / save_dt)) + 1

        out = None
        if record and self.out_dir is not None:
            out = self._open_outputs(n_frames)
            ft = save_dt * np.arange(n_frames, dtype=np.float64)
            np.save(os.path.join(self.out_dir, "frame_times.npy"), ft)
            self._write_meta({
                "params": asdict(self.p),
                "save_dt": save_dt, "save_every": save_every,
                "T": T, "n_steps": n_steps, "n_frames": n_frames,
                "save_angles": self.save_angles,
                "dtype": self.out_dtype.str,
                "model": "Grossmann et al., EPJ ST 224, 1325 (2015)",
                "integrator": "Euler-Maruyama"})
            self._record(out, 0)                  # initial state

        if print_every:
            print("Compiling numba kernels (one-time, ~10 s) ...",
                  flush=True)
        t0 = None
        for k in range(n_steps):
            self._one_step()
            if t0 is None:                        # Time measurement only AFTER the
                t0 = time.time()                  # first step (compile time)
            if out is not None and self.step % save_every == 0:
                self._record(out, self.step // save_every)
            if print_every and (k + 1) % print_every == 0:
                Pp, Pn = self.order_parameters()
                done = k                          # Steps since t0
                el = time.time() - t0
                ms = 1e3 * el / max(done, 1)
                eta = el / done * (n_steps - 1 - done) if done > 0 else float("inf")
                print(f"  Step {self.step:>9d}  t = {self.t:9.3f}   "
                      f"Phi_p = {Pp:6.4f}  Phi_n = {Pn:6.4f}   "
                      f"{ms:6.2f} ms/step   ETA {_fmt_eta(eta)}", flush=True)

        if out is not None:
            for v in out.values():
                v.flush()
        return self


# --- wrapper ---
def run_abm(*, L=20.0, rho0=150.0, N=0,
            mu_plus=3.2, mu_minus=0.032, xi_a=0.2, xi_r=0.1,
            kappa_0=10.0, D_phi=1.0, dt=5e-3, seed=12345,
            T=None, steps=None, save_dt=0.5,
            out=os.path.join("runs_abm", "run"), print_every=100,
            dtype=np.float32, save_angles=True, verbose=True):
    """Run the ABM and return the simulation.

    Model parameters as in Params; N > 0 takes precedence over rho0.

    T, steps     time span or number of steps
    save_dt      frame interval (multiple of dt)
    out          output directory; None writes nothing
    print_every  progress line every n steps (0 = silent)
    dtype        dtype of the saved trajectory
    save_angles  also write angles.npy
    """
    if (T is None) == (steps is None):
        raise ValueError("specify exactly one of T or steps.")

    cfg = dict(L=L, rho0=rho0, dt=dt, seed=seed, xi_a=xi_a, xi_r=xi_r,
               kappa_0=kappa_0, D_phi=D_phi,
               mu_plus=mu_plus, mu_minus=mu_minus)
    if N:
        cfg["N"] = N                          # N takes precedence over rho0
    p = Params(**cfg)

    sim = Simulation(p, out_dir=out, save_angles=save_angles, dtype=dtype)
    if verbose:
        print(f"L={p.L:g}  N={p.N}  rho0={p.rho0:g}  mu+={p.mu_plus:g}  "
              f"mu-={p.mu_minus:g}  xi_a={p.xi_a:g}  xi_r={p.xi_r:g}  "
              f"kappa0={p.kappa_0:g}  D_phi={p.D_phi:g}  dt={p.dt:g}  "
              f"seed={p.seed}")
        print("Output:", sim.out_dir if sim.out_dir else "(keine)")
    sim.run(T=T, n_steps=steps, save_dt=save_dt, print_every=print_every)
    if verbose:
        Pp, Pn = sim.order_parameters()
        print(f"End: t = {sim.t:g}   Phi_p = {Pp:.4f}   Phi_n = {Pn:.4f}")
    return sim