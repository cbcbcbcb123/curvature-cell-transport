"""Three-term preload gauge-invariance verification for the nuclear tension gate.

Verifies that simultaneously translating (N_SR, N_FE(kappa_n), N_c) by any constant
delta_N leaves cell mechanics, signalling dynamics, and migration speeds invariant
to floating-point precision for arbitrary nuclear rigidity scaling B.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from . import load_calibration
from .geometry import PathProfile, load_shell, standard_profiles
from .unified_model import observables, simulate


def shift_profile(profile: PathProfile, delta_n: float) -> PathProfile:
    """Shift both FE resultant N_FE(kappa_n) and resting baseline N_SR by delta_n."""
    data = profile.data.copy()
    data[:, 4] += delta_n  # nuclear_tension = N_FE(kappa_n)
    data[:, 6] += delta_n  # straight_tension = N_SR
    return replace(profile, data=data)


def verify_preload_gauge_invariance(
    parameters=None,
    shell=None,
    widths: tuple[float, ...] = (10.0, 5.911),
    B_values: tuple[float, ...] = (1.0, 0.5),
    delta_Ns: tuple[float, ...] = (-0.10, +0.10, +0.25),
    n: int = 12,
    dt_by_width: dict[float, float] | None = None,
) -> pd.DataFrame:
    """Verify invariance under (N_SR, N_FE, N_c) -> (N_SR + dN, N_FE + dN, N_c + dN)."""
    if parameters is None:
        parameters, _ = load_calibration()
    if shell is None:
        shell = load_shell()
    if dt_by_width is None:
        dt_by_width = {10.0: 0.08, 5.911: 0.02}

    n_sr = float(shell.resultants(0.0))
    rows = []
    for width_um in widths:
        dt = float(dt_by_width.get(width_um, min(0.08, 0.08 * (width_um / 10.0) ** 2 * (12.0 / n) ** 2)))
        for B_val in B_values:
            p_base = replace(parameters, width_um=float(width_um), B=float(B_val))
            profs = standard_profiles(shell, p_base)
            base_runs = {}
            base_obs = {}
            for pr in profs:
                r0 = simulate(
                    pr, p_base, n=n, dt=dt,
                    cycles=4 if pr.shape == "sine" else 3,
                    circle_horizon_min=1600.0 if pr.shape == "circle" else None,
                )
                _, _, df0 = observables(pr, p_base, r0)
                base_runs[pr.name] = r0
                base_obs[pr.name] = df0

            for dN in delta_Ns:
                p_sh = replace(p_base, tension_critical=p_base.tension_critical + float(dN))
                for pr in profs:
                    pr_sh = shift_profile(pr, float(dN))
                    r1 = simulate(
                        pr_sh, p_sh, n=n, dt=dt,
                        cycles=4 if pr.shape == "sine" else 3,
                        circle_horizon_min=1600.0 if pr.shape == "circle" else None,
                    )
                    _, _, df1 = observables(pr_sh, p_sh, r1)
                    t0, y0, v0, _ = base_runs[pr.name]
                    t1, y1, v1, _ = r1
                    df0 = base_obs[pr.name]
                    rows.append({
                        "width_um": float(width_um),
                        "B": float(B_val),
                        "delta_N_nN_um": float(dN),
                        "shifted_N_SR": n_sr + float(dN),
                        "shifted_N_c": float(p_sh.tension_critical),
                        "profile": pr.name,
                        "max_time_err_min": float(np.max(np.abs(t1 - t0))),
                        "max_state_err": float(np.max(np.abs(y1 - y0))),
                        "max_rel_state_err": float(np.max(np.abs(y1 - y0) / np.maximum(1.0, np.abs(y0)))),
                        "speed_err_um_h": float(abs(v1 - v0) * 60.0),
                        "max_s2_err": float(np.max(np.abs(df1["signal2"] - df0["signal2"]))),
                        "excess_n_err_nN_um": float(
                            np.max(np.abs(
                                (df1["tension_nN_um"] - p_sh.tension_critical)
                                - (df0["tension_nN_um"] - p_base.tension_critical)
                            ))
                        ),
                    })
    return pd.DataFrame(rows)
