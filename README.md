# curvature-cell-transport

Companion open-source modelling suite for:

> **Curvature-dependent cell migration shapes fastest paths in tissue models**  
> Bo Cheng, Zhao Xu, Yan Liu, Fanyu Li, Huan Gao, Qihui Sun, Lingwenyao Kong, Xi Wang, Longji Dong, Caiyun Wang, Lin Wang, Ting Wen\*, Tian Jian Lu\*, Ye Li\* & Feng Xu\*  
> Bioinspired Engineering and Biomechanics Center (BEBC), School of Life Science and Technology, Xi'an Jiaotong University, Xi'an, China

## Overview

This repository provides a standalone, CPU-reproducible Python implementation of the four-layer theoretical and computational framework presented in the manuscript:

1. **Dual-shell finite-element (FE) constitutive law** (`dual_shell_fe/`, `data/dual_shell_constitutive.csv`): 3D quasi-static cell-cortex and nuclear-envelope shells coupled by radial LINC springs inside curved microchannels, supplying the finite-nucleus outer-arc resultant table $N_{\mathrm{FE}}(\bar{\kappa}_n)$ and bending potential $\Delta U_{\mathrm{FE}}(\bar{\kappa}_n)$ (`10` curvature knots; resting baseline $N_{\mathrm{SR}} = 0.2506\,\mathrm{nN}\,\mu\mathrm{m}^{-1}$).
2. **Delayed mechanochemical switch and mass-conserving 3-pool actin PDE** (`geometry.py`, `unified_model.py`): Overdamped body–nucleus mechanics coupled to capstan wall attenuation, a tension-gated two-stage $\mathrm{Ca}^{2+}\text{–cPLA}_2$ relay ($\tau_1 = \tau_2 = 60\,\mathrm{min}$), and zero-flux 1D reaction–diffusion equations conserving combined cortical, axial-bundle, and cytosolic actin mass ($\langle u_c + u_a + g \rangle = 1$).
3. **Bifurcation structure, 0D reduction, Deborah resonance, and preload gauge invariance** (`phase_atlas.py`, `reduced_0d.py`, `fvm_continuation.py`, `deborah.py`, `preload_invariance.py`): Continuum BVP solver, spatially averaged 0D effective potential, full-space zero-flux finite-volume (`n = 24`) pseudo-arclength continuation with exact Jacobian spectrum stability, periodic-orbit Deborah-number hysteresis sweeps ($De_\lambda = 2\tau_{\mathrm{lag}}\bar{v}_s / \lambda$), and three-term preload shift-invariance verification.
4. **2D Eikonal tissue-network transport & Frozen-WT counterfactual bypass** (`eikonal_transport.py`, `data/eikonal_speed_lut_W10.csv`): Weighted Dijkstra travel-time solver, tortuosity-corrected harmonic homogenization estimator ($H_3 = h/\tau_{\mathrm{geom}}$), post-solve path-selection factor ($\eta_{\mathrm{sel}}$), and Frozen-WT predecessor-tree counterfactual analysis quantifying global route rewiring ($\mathcal{B}_{\mathrm{route}}$) and nucleus-scale lateral bypass displacement.

## Governing Equations

In units of $(\mu\mathrm{m}, \mathrm{min}, \mathrm{nN})$, with capstan factor $Q = \exp(-\mu_{\mathrm{cap}}\Theta_c)$ and bend-wall contact $C = 1 - \exp(-\Theta_c/\Theta_{\mathrm{contact}})$ over a $30\,\mu\mathrm{m}$ Euclidean chord:

$$\zeta_b \frac{\mathrm{d}s_b}{\mathrm{d}t} = b_{\mathrm{motor}} P_0 Q + F_a G S_2 \langle u_a \rangle (1 - Q)^2 - T_{\mathrm{ax}}, \qquad \zeta_{n,\mathrm{eff}} \frac{\mathrm{d}s_n}{\mathrm{d}t} = T_{\mathrm{ax}} - \frac{\mathrm{d}U_{\mathrm{bend}}}{\mathrm{d}s_n},$$

where $T_{\mathrm{ax}} = (K_0 Q + K_1 G S_2 \langle u_a \rangle)(s_b - s_n)$ and effective outer nuclear tension $N_{\mathrm{out}} = N_{\mathrm{SR}} + \sqrt{B}[N_{\mathrm{FE}}(\bar{\kappa}_n) - N_{\mathrm{SR}}] + \eta_{\mathrm{LINC}}\max(T_{\mathrm{ax}}, 0)/(2\pi\ell_{\mathrm{LINC}})$ gates the serial relay:

$$q = \mathrm{Ca}_{\mathrm{perm}}\,C\,\left[1 + \exp\!\left(-\frac{N_{\mathrm{out}} - N_c}{w_N}\right)\right]^{-1}, \qquad \tau_1 \frac{\mathrm{d}S_1}{\mathrm{d}t} = q - S_1, \qquad \tau_2 \frac{\mathrm{d}S_2}{\mathrm{d}t} = S_1 - S_2.$$

Across normalized transverse coordinate $x \in [0, 1]$ with reflecting zero-flux boundaries ($\partial_x u_i|_{x=0,1} = 0$):

$$\partial_t u_i = \frac{D_i}{W^2}\partial_{xx} u_i + R_i(x, u_c, u_a, g, S_2, C, s_\kappa), \qquad \langle u_c + u_a + g \rangle = 1.$$

## Installation

Python `>= 3.10` is required (reference environment: Python `3.13.7`, NumPy `2.2.6`, SciPy `1.16.2`, Pandas `2.3.3`, Numba `0.64.0`, scikit-image `0.25.2`, Pillow `12.1.1`, Matplotlib `3.10.6`).

```bash
git clone https://github.com/cbcbcbcb123/curvature-cell-transport.git
cd curvature-cell-transport
pip install -e .
```

Alternatively, install dependencies directly with `pip install -r requirements.txt`. Core PDE, bifurcation, Deborah-scaling, and 2D Eikonal solvers run on CPU without PyTorch. Install the optional `[fe]` extra (`pip install -e ".[fe]"`) to execute the 3D dual-shell FE solver in `dual_shell_fe/`.

## Quickstart

Run the full unit test suite (all tests run on CPU):

```bash
python -B -X utf8 -m unittest discover -s tests -v
```

Run the four self-contained scientific demonstrations:

```bash
python -B -X utf8 examples/01_microchannel_dynamics.py
python -B -X utf8 examples/02_bifurcation_0d_vs_pde.py
python -B -X utf8 examples/03_deborah_hysteresis_and_gauge.py
python -B -X utf8 examples/04_eikonal_synthetic_stroma.py
```

Run the continuum BVP phase-plane solver CLI (writes to `./outputs/phase_atlas/` by default):

```bash
python -B -X utf8 -m curvature_cell_transport.phase_atlas --transition-plane --output-dir outputs/phase_atlas
```

## Repository Structure

```text
curvature-cell-transport/
├── data/
│   ├── calibration.json                # Shared parameter dictionary and calibration anchors
│   ├── dual_shell_constitutive.csv     # Dual-shell FE outer resultant & bending-energy table
│   ├── bvp_reference_folds_W10.csv     # Verified continuum BVP fold coordinates at W = 10 um
│   └── eikonal_speed_lut_W10.csv       # Precomputed 33-point circular speed lookup table
├── src/curvature_cell_transport/
│   ├── __init__.py                     # Public package API and calibration loader
│   ├── geometry.py                     # Finite-nucleus footprint & 30-um chord operators
│   ├── unified_model.py                # Dual body-nucleus ODE + 3-pool actin PDE + RK4 solver
│   ├── phase_atlas.py                  # Continuum BVP nullclines, folds & linearization
│   ├── reduced_0d.py                   # Spatially averaged 0D effective potential & cusps
│   ├── fvm_continuation.py             # n = 24 zero-flux FVM pseudo-arclength continuation
│   ├── deborah.py                      # Periodic-orbit convergence & Deborah hysteresis sweep
│   ├── preload_invariance.py           # Three-term (N_SR, N_FE, N_c) gauge-invariance check
│   ├── eikonal_transport.py            # 2D Eikonal solver, H3 homogenization & counterfactuals
│   └── dual_shell_fe/                  # Optional 3D quasi-static dual-shell FE solver (PyTorch)
├── examples/
│   ├── 01_microchannel_dynamics.py
│   ├── 02_bifurcation_0d_vs_pde.py
│   ├── 03_deborah_hysteresis_and_gauge.py
│   └── 04_eikonal_synthetic_stroma.py
├── tests/
│   ├── test_unified_model.py
│   ├── test_phase_atlas.py
│   ├── test_reduction_and_invariance.py
│   ├── test_eikonal_transport.py
│   └── test_dual_shell_fe.py
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Data and Ethics Note

Raw human whole-slide histology images are governed by institutional ethics approval and are not redistributed in this repository; controlled access is available upon reasonable request to the lead contact (Feng Xu, `fengxu@mail.xjtu.edu.cn`). All mathematical models, frozen parameters, FE constitutive tables, quasi-steady speed lookup tables, and a deterministic synthetic tortuous porous-media benchmark (`generate_synthetic_ecm_mask`) are included here so that every solver can be verified and reused independently.

## License

Released under the [MIT License](LICENSE).
