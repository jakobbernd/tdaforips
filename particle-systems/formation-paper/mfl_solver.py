#!/usr/bin/env python3
"""Mean-field solver (finite volume) for the model of

    R. Grossmann, P. Romanczuk, M. Baer, L. Schimansky-Geier, "Pattern formation
    in active particle systems due to competing alignment interactions",
    EPJ ST 224, 1325 (2015); arXiv:1504.03034

Output:
    density.npy      (n_frames, Nx, Nx)      rho = f_0
    momentum.npy     (n_frames, Nx, Nx, 2)   w = (Re f_1, Im f_1)
    frame_times.npy  (n_frames,)
    meta.json        parameters
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, asdict
from functools import lru_cache

from scipy.fft import rfft, irfft

import numpy as np
from scipy.special import j0, j1

try:
    from numba import njit, prange
except ImportError as exc:                             # pragma: no cover
    raise ImportError(
        "mfl_solver.py requires numba (no fallback to pure Python/numpy "
        "Installation:  pip install numba") from exc


# --- interaction profiles (Eq. 2-4); same as in abm_solver.py, keep both in sync ---
R_CUT = 1.0          # interaction range (= anti-alignment radius)


def mu_profile(r, p):
    """mu(r), Eq. (3)/(4)."""
    r = np.asarray(r, dtype=float)
    out = np.zeros_like(r)
    inner = r <= p.xi_a
    outer = (r > p.xi_a) & (r <= R_CUT)
    out[inner] = p.mu_plus * (1.0 - (r[inner] / p.xi_a) ** 2)
    out[outer] = -p.mu_minus * 4.0 * (r[outer] - p.xi_a) * (R_CUT - r[outer]) \
        / (R_CUT - p.xi_a) ** 2
    return out


def kappa_profile(r, p):
    """kappa(r) = kappa_0 * Theta(xi_r - r)."""
    r = np.asarray(r, dtype=float)
    return np.where(r < p.xi_r, p.kappa_0, 0.0)


# --- finite-volume kernel (MUSCL + upwind), periodic in x, y, phi ---
@njit(inline="always", cache=True)
def _limit(a, b, kind):
    """TVD slope limiter; kind: 0 = minmod, 1 = van Leer, 2 = MC."""
    if a * b <= 0.0:
        return 0.0
    if kind == 0:                                   # minmod
        return a if abs(a) < abs(b) else b
    if kind == 1:                                   # van Leer
        return 2.0 * a * b / (a + b)
    c = 0.5 * (a + b)                               # MC
    m = 2.0 * a if abs(a) < abs(b) else 2.0 * b
    return m if abs(m) < abs(c) else c


@njit(inline="always", cache=True)
def _face(qm1, q, qp1, qp2, v, kind):
    """Upwind flux v*q at the face between q and qp1 (MUSCL)."""
    if v >= 0.0:
        return v * (q + 0.5 * _limit(q - qm1, qp1 - q, kind))
    return v * (qp1 - 0.5 * _limit(qp1 - q, qp2 - qp1, kind))


@njit(parallel=True, cache=True)
def _fv_transport_rhs(pf, cphi, sphi, F, dx, dphi, out, kind):
    """out = -div_r(v p) - d_phi(F p), conservative and positivity-preserving."""
    nphi, ny, nx = pf.shape
    for j in prange(nphi):
        a = cphi[j]
        b = sphi[j]
        jm2 = (j - 2) % nphi
        jm1 = (j - 1) % nphi
        jp1 = (j + 1) % nphi
        jp2 = (j + 2) % nphi
        for iy in range(ny):
            iym2 = (iy - 2) % ny
            iym1 = (iy - 1) % ny
            iyp1 = (iy + 1) % ny
            iyp2 = (iy + 2) % ny
            for ix in range(nx):
                ixm2 = (ix - 2) % nx
                ixm1 = (ix - 1) % nx
                ixp1 = (ix + 1) % nx
                ixp2 = (ix + 2) % nx
                q = pf[j, iy, ix]
                # --- x ---
                fr = _face(pf[j, iy, ixm1], q, pf[j, iy, ixp1], pf[j, iy, ixp2], a, kind)
                fl = _face(pf[j, iy, ixm2], pf[j, iy, ixm1], q, pf[j, iy, ixp1], a, kind)
                acc = -(fr - fl) / dx
                # --- y ---
                fr = _face(pf[j, iym1, ix], q, pf[j, iyp1, ix], pf[j, iyp2, ix], b, kind)
                fl = _face(pf[j, iym2, ix], pf[j, iym1, ix], q, pf[j, iyp1, ix], b, kind)
                acc -= (fr - fl) / dx
                # --- phi (the velocity depends on the position) ---
                vr = 0.5 * (F[j, iy, ix] + F[jp1, iy, ix])
                vl = 0.5 * (F[jm1, iy, ix] + F[j, iy, ix])
                fr = _face(pf[jm1, iy, ix], q, pf[jp1, iy, ix], pf[jp2, iy, ix], vr, kind)
                fl = _face(pf[jm2, iy, ix], pf[jm1, iy, ix], q, pf[jp1, iy, ix], vl, kind)
                acc -= (fr - fl) / dphi
                out[j, iy, ix] = acc


LIMITERS = {"minmod": 0, "vanleer": 1, "mc": 2}


# --- parameters ---
@dataclass
class MFLParams:
    """Model parameters (as in abm_solver.Params) and numerics."""
    L: float = 20.0
    rho0: float = 150.0

    mu_plus: float = 3.2
    mu_minus: float = 0.032
    xi_a: float = 0.2
    xi_r: float = 0.1
    kappa_0: float = 10.0
    D_phi: float = 1.0

    # numerics
    Nx: int = 0                 # grid points per direction (0 -> L / dx_target)
    dx_target: float = 0.1      # resolution if Nx = 0
    n_modes: int = 12           # angular modes of the initial perturbation
    n_phi: int = 64             # cells in phi
    limiter: str = "mc"         # slope limiter: minmod | vanleer | mc
    dt: float = 5e-3
    seed: int = 12345

    def __post_init__(self):
        if not self.Nx:
            self.Nx = int(round(self.L / self.dx_target))
        self.Nx = int(self.Nx)
        if self.Nx % 2:
            self.Nx += 1
        if self.n_modes < 1:
            raise ValueError("n_modes >= 1 required.")
        if self.n_phi % 2:
            self.n_phi += 1
        if self.limiter not in LIMITERS:
            raise ValueError(f"limiter must be in {sorted(LIMITERS)}.")
        if not 0.0 < self.xi_a < 1.0:
            raise ValueError("xi_a must be in (0,1).")

    @property
    def dx(self) -> float:
        return self.L / self.Nx


# --- symbols of the non-local operators (Eq. 18) ---
@lru_cache(maxsize=64)
def _leggauss(n):
    """Gauss-Legendre nodes (cached)."""
    return np.polynomial.legendre.leggauss(n)


def _gauss_legendre(a, b, n):
    x, w = _leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def mu_symbol(k, p, nq=256):
    """mu_k = int_0^1 dr r mu(r) J_0(k r)  (Eq. 18, left).

    Integrated separately on [0, xi_a] and [xi_a, 1], since mu has a kink at xi_a.
    """
    k = np.asarray(k, dtype=float)
    out = np.zeros(k.shape, dtype=float)
    for a, b in ((0.0, p.xi_a), (p.xi_a, R_CUT)):
        r, w = _gauss_legendre(a, b, nq)
        f = w * r * mu_profile(r, p)
        out += (j0(np.multiply.outer(k, r)) * f).sum(axis=-1)
    return out


def kappa_symbol(k, p, nq=256):
    """K_k = 2 int_0^inf dr r kappa(r) J_1(k r) / k  (Eq. 18, right).

    For k -> 0: K_0 = kappa_0 xi_r^3 / 3.
    """
    k = np.asarray(k, dtype=float)
    r, w = _gauss_legendre(0.0, p.xi_r, nq)
    f = w * r * kappa_profile(r, p)
    kk = np.where(k == 0.0, 1.0, k)                 # avoid division by zero
    val = 2.0 * (j1(np.multiply.outer(kk, r)) * f).sum(axis=-1) / kk
    zero = float((w * r ** 2 * kappa_profile(r, p)).sum())
    return np.where(k == 0.0, zero, val)


def _fmt_eta(seconds):
    """Seconds as h:mm:ss."""
    if not math.isfinite(seconds) or seconds < 0.0:
        return "--:--:--"
    s = int(round(seconds))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


# --- finite-volume solver (positivity-preserving) ---
class MFLFiniteVolume:
    """Conservative finite-volume method for Eq. (8)/(9)."""

    def __init__(self, params: MFLParams, out_dir=None, out_dtype=np.float32,
                 cfl=0.4):
        self.p = params
        self.out_dir = str(out_dir) if out_dir is not None else None
        self.out_dtype = np.dtype(out_dtype)
        p = params
        N = p.Nx

        k1 = 2.0 * np.pi * np.fft.fftfreq(N, d=p.dx)
        self.KX, self.KY = np.meshgrid(k1, k1, indexing="xy")   # [iy, ix]
        self.KMAG = np.hypot(self.KX, self.KY)

        # symbols of the non-local operators (Eq. 18)
        self.MU_K = self._symbol(mu_symbol)
        self.KAP_K = self._symbol(kappa_symbol)

        # complex derivative D = (d_x + i d_y)/2
        self.DZ = 0.5j * (self.KX + 1j * self.KY)

        self.step = 0
        self.t = 0.0
        self.rng = np.random.default_rng(p.seed)
        self.init_scale = 1.0
        self.k_band = None

        self.cfl = float(cfl)
        self.n_phi = p.n_phi
        self.dphi = 2.0 * np.pi / self.n_phi
        self.phi = (np.arange(self.n_phi) + 0.5) * self.dphi
        self.cos_phi = np.cos(self.phi)[:, None, None]
        self.sin_phi = np.sin(self.phi)[:, None, None]

        # non-negative modes for rfft; enough, since only mphi**2 is used
        self.mphi_r = np.arange(self.n_phi // 2 + 1, dtype=float)[:, None, None]

        # p(phi, y, x), disordered and homogeneous
        self.pf = np.full((self.n_phi, p.Nx, p.Nx),
                          p.rho0 / (2.0 * np.pi), dtype=float)

    # symbol on the k-grid, evaluated at the unique |k|
    def _symbol(self, fn):
        flat = self.KMAG.ravel()
        uniq, inv = np.unique(np.round(flat, 12), return_inverse=True)
        vals = np.empty_like(uniq)
        for a in range(0, len(uniq), 4096):
            b = min(a + 4096, len(uniq))
            vals[a:b] = fn(uniq[a:b], self.p)
        return vals[inv].reshape(self.KMAG.shape)

    def moments(self, pf=None):
        """rho = int p dphi,  f_1 = int p e^{i phi} dphi."""
        pf = self.pf if pf is None else pf
        rho = pf.sum(axis=0) * self.dphi
        f1 = ((pf * self.cos_phi).sum(axis=0)
              + 1j * (pf * self.sin_phi).sum(axis=0)) * self.dphi
        return rho, f1

    def fields(self):
        rho, f1 = self.moments()
        return rho, np.stack([f1.real, f1.imag], axis=-1)

    def mass(self):
        return float(self.pf.sum() * self.dphi * self.p.dx ** 2)

    def order_parameters(self):
        """Global order parameters, cf. Eq. (5):
        Phi_p = |int w d^2r| / int rho d^2r,  Phi_n = |int f_2 d^2r| / int rho.
        """
        pf = self.pf
        m0 = pf.sum() * self.dphi
        f1 = ((pf * self.cos_phi).sum() + 1j * (pf * self.sin_phi).sum()) * self.dphi
        c2, s2 = np.cos(2 * self.phi)[:, None, None], np.sin(2 * self.phi)[:, None, None]
        f2 = ((pf * c2).sum() + 1j * (pf * s2).sum()) * self.dphi
        return float(abs(f1) / m0), float(abs(f2) / m0)

    def force(self, pf):
        """F(r, phi) = 2 pi Im[c e^{-i phi}] with c = mu_D f_1 - K_D D f_0."""
        rho, f1 = self.moments(pf)
        ch = self.MU_K * np.fft.fft2(f1) - self.KAP_K * (self.DZ * np.fft.fft2(rho))
        c = np.fft.ifft2(ch)
        return 2.0 * np.pi * (c.imag[None] * self.cos_phi
                              - c.real[None] * self.sin_phi)

    def _transport_rhs(self, pf, out=None):
        """-div_r (v p) - d_phi (F p)  (numba kernel)."""
        F = self.force(pf)
        if out is None:
            out = np.empty_like(pf)
        _fv_transport_rhs(pf, self.cos_phi.ravel(), self.sin_phi.ravel(),
                          F, self.p.dx, self.dphi, out,
                          LIMITERS[self.p.limiter])
        return out


    def _diffuse_phi(self, pf, dt):
        """Exact solution of d_t p = D_phi d^2_phi p (positivity-preserving)."""
        if self.p.D_phi <= 0.0 or dt <= 0.0:
            return pf
        damp = np.exp(-self.p.D_phi * dt * (self.mphi_r ** 2))
        return np.ascontiguousarray(
            irfft(rfft(pf, axis=0, workers=-1) * damp,
                  n=self.n_phi, axis=0, workers=-1))

    def max_dt(self, pf=None):
        """CFL bound of the unsplit 3D transport."""
        F = self.force(self.pf if pf is None else pf)
        fmax = float(np.abs(F).max())
        rate = math.sqrt(2.0) / self.p.dx + fmax / self.dphi
        return self.cfl / max(rate, 1e-12)

    def _advance(self, dt):
        """One Strang step of length dt."""
        self.pf = self._diffuse_phi(self.pf, 0.5 * dt)
        p1 = self.pf + dt * self._transport_rhs(self.pf)          # SSP-RK2
        self.pf = 0.5 * (self.pf + p1 + dt * self._transport_rhs(p1))
        self.pf = self._diffuse_phi(self.pf, 0.5 * dt)
        self.step += 1
        self.t += dt

    def set_initial_condition(self, kind="shot_noise", amplitude=None,
                              k_band=8.0):
        """Perturbation of the disordered state p_0 = rho_0 / (2 pi).

        kind  "shot_noise"  white noise with the spectral density of N = rho_0 L^2
                            particles (Var[f_n(k)] = rho_0 / dx^2 per mode)
              "white"       only rho, relative amplitude `amplitude`
              "none"        homogeneous
        """
        p = self.p
        N, dx = p.Nx, p.dx
        p0 = p.rho0 / (2.0 * np.pi)
        self.init_scale = 1.0

        if kind == "none":
            self.pf = np.full((self.n_phi, N, N), p0)
            return self

        mask = (self.KMAG <= k_band)
        self.k_band = float(k_band)

        fh = np.zeros((p.n_modes + 1, N, N), dtype=complex)
        fh[0, 0, 0] = p.rho0 * N * N               # keep the mass exact

        rng = self.rng
        if kind == "shot_noise":
            s0 = math.sqrt(p.rho0 / dx ** 2) * (1.0 if amplitude is None else amplitude)
            fh[0] += np.fft.fft2(rng.normal(0.0, s0, (N, N))) * mask
            for n in range(1, p.n_modes + 1):
                z = (rng.normal(0.0, s0 / math.sqrt(2.0), (N, N))
                     + 1j * rng.normal(0.0, s0 / math.sqrt(2.0), (N, N)))
                fh[n] = np.fft.fft2(z) * mask
        elif kind == "white":
            amp = 1e-3 if amplitude is None else amplitude
            fh[0] += np.fft.fft2(rng.normal(0.0, amp * p.rho0, (N, N))) * mask
        else:
            raise ValueError(f"unknown initial condition {kind!r}")
        fh[0, 0, 0] = p.rho0 * N * N               # keep the mass exact

        # reconstruction on the phi-grid
        pf = np.zeros((self.n_phi, N, N))
        f0 = np.fft.ifft2(fh[0]).real
        pf += f0[None]
        for n in range(1, p.n_modes + 1):
            fn = np.fft.ifft2(fh[n])
            pf += 2.0 * (fn.real[None] * np.cos(n * self.phi)[:, None, None]
                         + fn.imag[None] * np.sin(n * self.phi)[:, None, None])
        pf /= 2.0 * np.pi

        # Positivity: full shot noise on a dx ~ 0.1 grid exceeds the mean value and
        # would give a negative initial density, so pf is rescaled once.
        pmin = float(pf.min())
        if pmin < 0.05 * p0:
            s = 0.95 * p0 / (p0 - pmin)
            pf = p0 + s * (pf - p0)
            self.init_scale = float(s)
            print(f"Initial perturbation scaled to {s:.3g} x shot noise "
                  f"(Positivity: min p >= 0.05 p_0).", flush=True)
        self.pf = pf
        return self

    def _open_outputs(self, n_frames):
        """Create the .npy files in full size (open_memmap)."""
        os.makedirs(self.out_dir, exist_ok=True)
        N = self.p.Nx
        return {"rho": np.lib.format.open_memmap(
                    os.path.join(self.out_dir, "density.npy"), mode="w+",
                    dtype=self.out_dtype, shape=(n_frames, N, N)),
                "w": np.lib.format.open_memmap(
                    os.path.join(self.out_dir, "momentum.npy"), mode="w+",
                    dtype=self.out_dtype, shape=(n_frames, N, N, 2))}

    def _record(self, out, idx):
        rho, wf = self.fields()
        out["rho"][idx] = rho
        out["w"][idx] = wf

    def _write_meta(self, meta):
        with open(os.path.join(self.out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def run(self, T, save_dt=0.5, print_every=100, record=True,
            adaptive=True, dt_max=None):
        """Integrate up to t + T with a CFL-adaptive time step."""

        p = self.p
        t_end = self.t + T
        dt_cap = dt_max if dt_max is not None else p.dt
        n_frames = int(round(T / save_dt)) + 1
        if abs((n_frames - 1) * save_dt - T) > 1e-9:
            raise ValueError(
                f"T = {T} is not an integer multiple of save_dt = "
                f"{save_dt}; the frame grid t = 0, save_dt, ..., T would not be "
                f"closed (the last frame would remain empty).")

        out = None
        if record and self.out_dir is not None:
            out = self._open_outputs(n_frames)
            # exact grid, not the accumulated self.t
            ft = save_dt * np.arange(n_frames, dtype=np.float64)
            np.save(os.path.join(self.out_dir, "frame_times.npy"), ft)
            self._write_meta({
                "params": asdict(self.p),
                "cfl": self.cfl, "adaptive": bool(adaptive),
                "save_dt": save_dt, "T": T, "n_frames": n_frames,
                "k_band": self.k_band, "init_scale": self.init_scale,
                "dtype": self.out_dtype.str,
                "model": "Grossmann et al., EPJ ST 224, 1325 (2015), Gl. (8)/(9)",
                "integrator": "Strang: FV-MUSCL/SSP-RK2 + exact phi diffusion"})
            self._record(out, 0)
        next_frame = self.t + save_dt
        frame = 1

        if print_every:
            print("Compiling the numba cores ...",
                  flush=True)
        n0 = self.step
        t0 = None
        t_start = self.t
        while self.t < t_end - 1e-12:
            dt = dt_cap
            if adaptive:
                dt = min(dt, self.max_dt())
            dt = min(dt, t_end - self.t)
            if out is not None:
                dt = min(dt, next_frame - self.t)
            if dt <= 0:
                break
            self._advance(dt)
            if t0 is None:                    # Time measurement only AFTER the
                t0 = time.time()              # first step (compile time)
                t_start = self.t
            if not np.isfinite(self.mass()):
                raise FloatingPointError(f"Solution diverges at t = {self.t:g}.")
            if self.t >= next_frame - 1e-12:
                if out is not None and frame < n_frames:
                    self._record(out, frame)
                    frame += 1
                next_frame += save_dt
            if print_every and (self.step - n0) % print_every == 0:
                Pp, Pn = self.order_parameters()
                rho, _ = self.fields()
                el = time.time() - t0
                done = max(self.step - n0 - 1, 1)
                span = self.t - t_start
                eta = el * (t_end - self.t) / span if span > 0 else float("inf")
                print(f"  t = {self.t:8.3f}  Step {self.step:>8d}  "
                      f"Phi_p = {Pp:6.4f}  Phi_n = {Pn:6.4f}   "
                      f"rho = [{rho.min():7.2f}, {rho.max():7.2f}]  "
                      f"min p = {self.pf.min():9.2e}  dt = {dt:.2e}  "
                      f"{1e3*el/done:6.2f} ms/step  ETA {_fmt_eta(eta)}",
                      flush=True)

        if out is not None:
            for v in out.values():
                v.flush()
        return self


# --- wrapper ---
def run_mfl(*, T, L=20.0, rho0=150.0,
            mu_plus=3.2, mu_minus=0.032, xi_a=0.2, xi_r=0.1,
            kappa_0=10.0, D_phi=1.0,
            Nx=0, dx=0.1, n_modes=12, n_phi=64, limiter="mc",
            dt=5e-3, cfl=0.4, seed=12345, save_dt=0.5,
            init="shot_noise", init_amplitude=None, k_band=8.0,
            out=os.path.join("runs_mfl", "run"), print_every=100,
            adaptive=True, dtype=np.float32, verbose=True):
    """Run the MFL solver and return it.

    Model parameters as in MFLParams.

    Nx, dx       grid points per direction; Nx = 0 -> round(L / dx)
    n_modes      angular modes of the initial perturbation
    n_phi        cells in phi
    limiter      "minmod" | "vanleer" | "mc"
    dt, cfl      upper bound of the time step and CFL number
    adaptive     False: fixed time step dt
    T, save_dt   time span and frame interval; T must be a multiple of save_dt
    seed         seed of the initial perturbation
    init         "shot_noise" | "white" | "none"
    k_band       the initial perturbation is limited to |k| <= k_band; without
                 this the initial density becomes negative on a dx = 0.1 grid
    out          output directory; None writes nothing
    print_every  progress line every n steps (0 = silent)
    dtype        dtype of the saved frames
    """
    p = MFLParams(L=L, rho0=rho0, mu_plus=mu_plus, mu_minus=mu_minus,
                  xi_a=xi_a, xi_r=xi_r, kappa_0=kappa_0, D_phi=D_phi,
                  Nx=Nx, dx_target=dx, n_modes=n_modes, n_phi=n_phi,
                  limiter=limiter, dt=dt, seed=seed)

    sim = MFLFiniteVolume(p, out_dir=out, out_dtype=dtype, cfl=cfl)
    sim.set_initial_condition(init, amplitude=init_amplitude, k_band=k_band)
    if verbose:
        print(f"L={p.L:g}  Nx={p.Nx}  dx={p.dx:g}  n_modes={p.n_modes}  "
              f"n_phi={p.n_phi}  rho0={p.rho0:g}  mu+={p.mu_plus:g}  "
              f"mu-={p.mu_minus:g}  xi_a={p.xi_a:g}  xi_r={p.xi_r:g}  "
              f"kappa0={p.kappa_0:g}  D_phi={p.D_phi:g}  dt={p.dt:g}  "
              f"seed={p.seed}")
        print("Ausgabe:", sim.out_dir if sim.out_dir else "(keine)")
    sim.run(T=T, save_dt=save_dt, print_every=print_every, adaptive=adaptive)
    if verbose:
        Pp, Pn = sim.order_parameters()
        print(f"Ende: t = {sim.t:g}   Phi_p = {Pp:.4f}   Phi_n = {Pn:.4f}")
    return sim
