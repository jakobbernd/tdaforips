# Formation of clusters and coarsening in weakly interacting diffusions

This repository contains the code for the paper **Formation of clusters and coarsening in weakly interacting diffusions** by Nicolai Gerber, Rishabh Gvalani, Martin Hairer, Greg Pavliotis, André Schlichting:
[https://arxiv.org/abs/2510.17629](https://arxiv.org/abs/2510.17629):

# Getting started

This repo contains a Julia package `AggDiff` which implements the Scharfetter-Gummel scheme for numerically solving aggregation-diffusion equations (Schlichting, A., & Seis, C. (2022). The Scharfetter–Gummel scheme for aggregation–diffusion equations. IMA Journal of Numerical Analysis, 42(3), 2361-2402.).
The package is located in the [/AggDiff](/AggDiff) folder. The experiments to reproduce the figures from the paper are in the [/experiments/coarsening_paper/](/experiments/coarsening_paper/) folder.

In order to run the experiments, Inside the `julia` prompt, execute:
```
using Pkg; Pkg.activate("./experiments"); Pkg.develop(path="./AggDiff"); using Revise; using AggDiff
```

Revise will make sure that you can make changes in the package `AggDiff` without having to restart `julia`.

Then, take any julia file from the [/experiments/coarsening_paper/](/experiments/coarsening_paper/) folder and execute it to reproduce the corresponding figure from the paper.

# Where can I find the figures from the paper?

Figure 1.1: [experiments/coarsening_paper/initial-clustering/particles.png](experiments/coarsening_paper/initial-clustering/particles.png)

Figure 1.1: [experiments/coarsening_paper/initial-clustering/SG-time-heatmap.png](experiments/coarsening_paper/initial-clustering/SG-time-heatmap.png)

Figure 1.2: [experiments/coarsening_paper/coalesence/particles_coalescence.png](experiments/coarsening_paper/coalesence/particles_coalescence.png)

Figure 1.3: [experiments/coarsening_paper/mass-dynamics-3-clusters/SG-time-evolution.png](experiments/coarsening_paper/mass-dynamics-3-clusters/SG-time-evolution.png)

Figure 1.3: [experiments/coarsening_paper/mass-dynamics-3-clusters/SG-time-heatmap.png](experiments/coarsening_paper/mass-dynamics-3-clusters/SG-time-heatmap.png)

Figure 1.4: [experiments/coarsening_paper/mass-dynamics-2-clusters-mass-almost-same/2-clusters-masses-with-heatmap.png](experiments/coarsening_paper/mass-dynamics-2-clusters-mass-almost-same/2-clusters-masses-with-heatmap.png)

Figure 3.1: [experiments/coarsening_paper/bifurcations/bifurcation_diagram.pdf](experiments/coarsening_paper/bifurcations/bifurcation_diagram.pdf)

Figure 3.2: [experiments/coarsening_paper/single-cluster-state-plot/single-cluster-state.pdf](experiments/coarsening_paper/single-cluster-state-plot/single-cluster-state.pdf)

Figure 4.1: [experiments/coarsening_paper/mass-dynamics-3-clusters/clusters-masses-comparison.png](experiments/coarsening_paper/mass-dynamics-3-clusters/clusters-masses-comparison.png)

Figure 4.2: [experiments/coarsening_paper/piecewiseparabolapotential/mass-dynamics-3-clusters/potential.png](experiments/coarsening_paper/piecewiseparabolapotential/mass-dynamics-3-clusters/potential.png)

Figure 4.2: [experiments/coarsening_paper/piecewiseparabolapotential/mass-dynamics-3-clusters/clusters-masses-comparison.png](experiments/coarsening_paper/piecewiseparabolapotential/mass-dynamics-3-clusters/clusters-masses-comparison.png)

Figure 4.3: [experiments/coarsening_paper/V-effective-approx/Veff-approximation.pdf](experiments/coarsening_paper/V-effective-approx/Veff-approximation.pdf)

Figure 4.4: [experiments/coarsening_paper/free-energy-landscape/free_energy_landscape.png](experiments/coarsening_paper/free-energy-landscape/free_energy_landscape.png)

