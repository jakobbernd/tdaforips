"""Verification of mfl_solver.py.

Test 1  mass conservation (measured during tests 2 and 3)
Test 2  free transport: a density wave decays like J_0(k t)
Test 3  wavelength of the pattern for parameter set (B) of Fig. 11 in
        Grossmann et al., EPJ ST 224, 1325 (2015)

Run:  python verify_mfl.py     (about 1 minute)
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j0

from mfl_solver import MFLParams, MFLFiniteVolume


def advance(sim, T):
    """Integrate the solver over a time span T."""
    sim.run(T=T, save_dt=T, print_every=0, record=False)


def wavelength(w, L):
    """Lambda = 2 pi / k_peak, where k_peak maximises the shell-averaged spectrum S_w(k)."""
    N = w.shape[0]
    S = (np.abs(np.fft.fft2(w[..., 0] - w[..., 0].mean())) ** 2
         + np.abs(np.fft.fft2(w[..., 1] - w[..., 1].mean())) ** 2)
    m = np.fft.fftfreq(N, d=1 / N)                # wave numbers in units of 2 pi / L
    shell = np.floor(np.hypot(*np.meshgrid(m, m))).astype(int).ravel()
    S_shell = np.bincount(shell, weights=S.ravel()) / np.bincount(shell)
    k_peak = (np.argmax(S_shell[:N // 2]) + 0.5) * 2 * np.pi / L
    return 2 * np.pi / k_peak


def test_transport():
    """No interaction, no noise: the particles move on straight lines."""
    L, a, T, dt_out = 10.0, 0.5, 8.0, 0.1
    k = 2 * np.pi / L
    p = MFLParams(L=L, rho0=100.0, mu_plus=0.0, mu_minus=0.0, kappa_0=0.0,
                  D_phi=0.0, Nx=200, n_phi=32, dt=0.02)
    sim = MFLFiniteVolume(p)

    # density wave in x, all directions equally likely; pf has axes (phi, y, x)
    x = (np.arange(p.Nx) + 0.5) * p.dx
    sim.pf *= 1 + a * np.cos(k * x)

    t, A, M = [], [], []
    for i in range(round(T / dt_out) + 1):
        if i > 0:
            advance(sim, dt_out)
        rho, _ = sim.fields()
        t.append(sim.t)
        A.append(2 * np.mean((rho / p.rho0 - 1) * np.cos(k * x)))
        M.append(sim.mass())
    t, A, M = np.array(t), np.array(A), np.array(M)

    print("Test 2: free transport")
    print(f"  largest deviation |A(t)/a - J_0(k t)|: {np.abs(A / a - j0(k * t)).max():.1e}")
    print(f"  largest mass deviation |M(t)/M(0) - 1|: {np.abs(M / M[0] - 1).max():.1e}")

    plt.figure(figsize=(5.5, 3.2))
    plt.axhline(0, color="0.8", lw=0.8)
    plt.plot(k * t, j0(k * t), color="black", lw=1.2, label=r"exact, $J_0(kt)$")
    plt.plot(k * t[::2], 2 * A[::2], "o", color="#2a78d6", ms=4,
             label=r"solver, $2A(t)$")
    plt.xlabel(r"$kt$")
    plt.ylabel("amplitude")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("./verify_cache/verify_transport.pdf")


def test_wavelength():
    """Parameter set (B): a pattern of finite wavelength grows."""
    L = 20.0
    p = MFLParams(L=L, rho0=100.0, mu_plus=1.0, mu_minus=0.05, kappa_0=15.0,
                  xi_a=0.2, xi_r=0.1, D_phi=1.0, Nx=300, n_phi=32, dt=0.02)
    sim = MFLFiniteVolume(p)

    # disordered state plus small random noise in every cell
    rng = np.random.default_rng(1)
    sim.pf *= 1 + 1e-3 * rng.standard_normal(sim.pf.shape)

    print("Test 3: wavelength for parameter set (B)")
    print("  paper: growth rate maximal at k ~ 5, i.e. Lambda_lin ~ 1.26")
    print("    t  Lambda    Phi_p")
    M = [sim.mass()]
    for _ in range(5):
        advance(sim, 1.0)
        _, w = sim.fields()
        Phi_p, _ = sim.order_parameters()
        M.append(sim.mass())
        print(f"  {sim.t:3.0f}  {wavelength(w, L):6.4f}  {Phi_p:.1e}")
    M = np.array(M)
    print(f"  largest mass deviation |M(t)/M(0) - 1|: {np.abs(M / M[0] - 1).max():.1e}")

if __name__ == "__main__":
    test_transport()
    test_wavelength()
