"""Verification of abm_solver.py.

Order parameters Phi_p and Phi_n for the seven parameter sets of Figs. 4-10
in Grossmann et al., EPJ ST 224, 1325 (2015).

Run:  python verify_abm.py     (about 2.5 hours)
"""

import numpy as np

from abm_solver import Params, Simulation

# state, figure, rho0, mu_plus, mu_minus, Phi_p and Phi_n stated in the paper
SETS = [
    ("polar bands",           4,  20, 4.0, 0.004,  0.65,  0.33),
    ("disordered clusters",   5,  20, 4.0, 0.1,    0.021, 0.02),
    ("nematic order",         6,  20, 0.0, 4.0,    0.0,   0.93),
    ("polar order",           7, 150, 1.6, 0.0016, 0.92,  0.73),
    ("mesoscale turbulence",  8, 150, 1.6, 0.008,  0.01,  0.01),
    ("vortex lattice",        9, 150, 3.2, 0.032,  0.0,   0.01),
    ("rotating clusters",    10, 150, 1.6, 1.024,  0.06,  0.02),
]

T = 200.0        # length of a run
T_MIN = 100.0    # the order parameters are averaged over t >= T_MIN
DT_OUT = 0.5     # time between two snapshots


def measure(rho0, mu_plus, mu_minus):
    """Mean and standard deviation of (Phi_p, Phi_n) over the snapshots."""
    p = Params(L=20.0, rho0=rho0, mu_plus=mu_plus, mu_minus=mu_minus,
               xi_a=0.2, xi_r=0.1, kappa_0=10.0, D_phi=1.0, dt=5e-3, seed=1)
    sim = Simulation(p)
    steps = round(DT_OUT / p.dt)
    Phi = []
    for i in range(1, round(T / DT_OUT) + 1):
        sim.run(n_steps=steps, save_dt=DT_OUT, print_every=0, record=False)
        if i * DT_OUT >= T_MIN:
            Phi.append(sim.order_parameters())
    return np.mean(Phi, axis=0), np.std(Phi, axis=0)


if __name__ == "__main__":
    print("state                 Fig. |  Phi_p  +-  std   paper |"
          "  Phi_n  +-  std   paper")
    for name, fig, rho0, mu_plus, mu_minus, Phi_p_paper, Phi_n_paper in SETS:
        (Phi_p, Phi_n), (std_p, std_n) = measure(rho0, mu_plus, mu_minus)
        print(f"{name:21s} {fig:4d} | {Phi_p:.4f} +- {std_p:.4f}  {Phi_p_paper:5g} |"
              f" {Phi_n:.4f} +- {std_n:.4f}  {Phi_n_paper:5g}", flush=True)
