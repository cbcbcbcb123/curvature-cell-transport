"""Periodic-orbit convergence and Deborah-number effector-curvature hysteresis solver."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar


WIDTHS = (10.0, 5.911)
K_PEAK_HMC = 4.0 * np.pi**2 * 50.0 / 100.0**2
V_STRAIGHT_UM_MIN = 19.74 / 60.0
TAU = (1., 1.5, 2., 3., 5., 7.5, 10., 13., 17., 20., 25., 30., 38.,
       45., 60., 80., 100., 120., 150., 180., 220., 260., 300.)
PUSH = (.16, .2, .25, .32, .4, .50, .63, .8, 1., 1.25, 1.6, 2.,
        2.6, 3.4, 4.5, 6., 8., 12., 18., 26., 39., 60., 90., 128.)
LAMBDA = (50., 60., 72., 85., 100., 120., 145., 180., 220., 265., 320., 400.)
METRICS = ("area_s2_ccw", "exit_crest_paired", "phase_s2_peak_shift")
SCAN_NAMES = ("tau", "push", "lambda_fixed_aspect", "lambda_fixed_peak")


def cycle(profile, p, n, dt, start, horizon, stride):
    from .unified_model import time_integrate

    t, y = time_integrate(start, profile.lookup_period, profile.data, p, n, dt, stride,
                           int(horizon / (dt * stride)) + 1, profile.period_um)
    space = y[:, 1]
    if not np.isfinite(y).all():
        raise ValueError("nonfinite state")
    if space[-1] < profile.period_um:
        if np.any(np.diff(space) < 0.0):
            raise ValueError("backtracking; full cycle not completed")
        raise ValueError("no full cycle within the stated integration horizon")
    if np.any(np.diff(space) <= 0.0):
        raise ValueError("nonmonotone passage before completing the period")
    # Close the sampled orbit at the interpolated end event, preserving spatial translation.
    weight = (profile.period_um - space[-2]) / (space[-1] - space[-2])
    t[-1] = t[-2] + weight * (t[-1] - t[-2])
    y[-1] = y[-2] + weight * (y[-1] - y[-2])
    return t, y


def converge_cycle(profile, params, n=12, refine=False):
    from .unified_model import steady_extension

    p = params.packed()
    length = profile.period_um
    nominal_v = params.push_nN * params.basal_motor / (params.drag_body + params.drag_nucleus)
    # The geometry traversal step also shrinks at forced high velocity.
    dt = min(.08 * (params.width_um / 10.)**2 * (12 / n)**2,
             .15 / (2 * max(nominal_v, .1)), params.tau1_min / 15.)
    dt /= 2 if refine else 1
    stride = max(1, round(min(.96, length / (700 * max(nominal_v, .07))) / dt))
    horizon = min(60000., max(2400., 9. * length / max(nominal_v, .014)))
    a, c = .13, .38
    initial = np.r_[steady_extension(profile.data[0], p, a, 0.), 0., 0., 0.,
                    np.repeat(c, n), np.repeat(a, n), np.repeat(1 - a - c, n)]
    residual, period_error = np.inf, np.inf
    elapsed, previous_period = 0., None
    max_elapsed = max(240000., 12. * (params.tau1_min + params.tau2_min))
    for cycles in range(1, 401):
        t, y = cycle(profile, p, n, dt, initial, horizon, stride)
        period = float(t[-1])
        next_initial = y[-1].copy()
        next_initial[:2] -= length
        elapsed += period
        keep = np.arange(len(initial)) != 1
        residual = float(np.max(np.abs(next_initial[keep] - initial[keep]) /
                                np.maximum(1., np.abs(initial[keep]))))
        period_error = abs(period / previous_period - 1) if previous_period else np.inf
        if (cycles >= 4 and elapsed >= 6 * (params.tau1_min + params.tau2_min)
                and residual < 2e-7 and period_error < 2e-7):
            speed = length / period
            mass_error = float(np.max(np.abs(y[:, 4:].sum(axis=1) / n - 1)))
            if mass_error > 2e-9 or y[:, 4:].min() < -1e-9:
                raise ValueError(f"nonphysical density or conservation error {mass_error:.3g}")
            return t, y, speed, dict(cycles=cycles, cycle_residual=residual, dt_min=dt,
                                      duration_total_min=elapsed, grid_n=n,
                                      mass_error=mass_error, period_relative_error=period_error)
        if elapsed > max_elapsed:
            break
        initial, previous_period = next_initial, period
    raise ValueError(f"periodic closure unresolved (state {residual:.2g}, period {period_error:.2g})")


def signed_branch_gap(kappa, signal):
    """Compare rising and falling signals at exactly the same normalized curvature."""
    pivot = int(np.argmax(kappa))
    if pivot <= 0 or pivot >= len(kappa) - 1:
        raise RuntimeError("Bend does not contain a resolved interior curvature crest")
    common = np.linspace(max(kappa[0], kappa[-1]), kappa[pivot], 1025)
    crest_to_exit = np.interp(common, kappa[pivot:][::-1], signal[pivot:][::-1])
    entrance_to_crest = np.interp(common, kappa[:pivot + 1], signal[:pivot + 1])
    gap = crest_to_exit - entrance_to_crest
    tolerance = max(5e-10, 0.005 * np.max(np.abs(gap)))
    # Tiny numerical ripples and the common endpoints do not count as self-crossings.
    informative = np.sign(gap[1:-1][np.abs(gap[1:-1]) > tolerance])
    crossings = int(np.count_nonzero(informative[1:] != informative[:-1]))
    return crossings, float(np.trapezoid(np.abs(gap), common)), float(np.min(gap))


def phase_metrics(profile, p, t, y):
    from .unified_model import metrics_sample

    n = (y.shape[1] - 4) // 3
    phases = np.linspace(0, 1, 2049)
    space = np.concatenate((phases[:-1] / 2, .5 + phases / 2)) * profile.period_um
    source_s = y[:, 1]
    axial = y[:, 4 + n:4 + 2*n].mean(axis=1)
    ax = np.interp(space, source_s, axial)
    S2 = np.interp(space, source_s, y[:, 3])
    extension = np.interp(space, source_s, y[:, 0] - source_s)
    geos, forces = metrics_sample(space, extension, ax, S2, profile.lookup_period,
                                  profile.data, p.packed())
    if np.min(forces[:, 1]) <= 0.:
        raise ValueError("nonpositive resolved nuclear velocity inside complete sampled period")
    peak = 4 * np.pi**2 * profile.amplitude_um / profile.wavelength_um**2
    half_rows = []
    for offset in (0, len(phases) - 1):
        use = slice(offset, offset + len(phases))
        s = S2[use]
        kappa = geos[use, 0] / peak
        speed = forces[use, 1]
        cross, unsigned, min_gap = signed_branch_gap(kappa, s)
        phase_at_peak = float(phases[np.argmax(s)]) if np.ptp(s) > 1e-10 else np.nan
        exit_speed = np.max(speed[(phases >= 5/8) & (phases <= 7/8)])
        crest_speed = np.min(speed[(phases >= 3/8) & (phases <= 5/8)])
        half_rows.append((
            -float(np.trapezoid(s, kappa)), unsigned, min_gap, cross,
            phase_at_peak - .5, np.ptp(s), exit_speed / crest_speed,
        ))
    values = np.asarray(half_rows)
    return dict(
        area_s2_ccw=float(values[:, 0].mean()),
        area_s2_green_literal=float(-values[:, 0].mean()),
        area_s2_unsigned=float(values[:, 1].mean()),
        min_s2_branch_gap=float(values[:, 2].min()),
        s2_self_crossings_signed_bends=int(values[:, 3].sum()),
        phase_s2_peak_shift=float(np.nanmean(values[:, 4])) if np.isfinite(values[:, 4]).any() else np.nan,
        phase_s2_peak_shift_signed_bend_difference=float(np.abs(np.diff(values[:, 4]))[0]),
        s2_range=float(values[:, 5].mean()),
        exit_crest_continuous_extrema=float(values[:, 6].mean()),
        full_period_global_vmax_vmin=float(forces[:, 1].max() / forces[:, 1].min()),
        minimum_speed_um_min=float(forces[:, 1].min()),
    )

def evaluate_deborah_point(profile, params, n=12, refine=False):
    """Converge a periodic orbit on a sinusoidal channel and return Deborah & hysteresis metrics."""
    t, y, speed_um_min, info = converge_cycle(profile, params, n=n, refine=refine)
    metrics = phase_metrics(profile, params, t, y)
    tau_lag_min = float(params.tau1_min + params.tau2_min)
    de_lambda = float(2.0 * tau_lag_min * speed_um_min / profile.wavelength_um)
    de_arc = float(2.0 * tau_lag_min * speed_um_min / profile.period_um)
    return {
        "tau1_min": float(params.tau1_min),
        "tau2_min": float(params.tau2_min),
        "tau_lag_min": tau_lag_min,
        "width_um": float(params.width_um),
        "wavelength_um": float(profile.wavelength_um),
        "amplitude_um": float(profile.amplitude_um),
        "speed_um_h": float(speed_um_min * 60.0),
        "De_lambda": de_lambda,
        "De_arc": de_arc,
        **metrics,
        **info,
    }


def sweep_deborah_lag(
    taus,
    parameters=None,
    shell=None,
    amplitude_um=50.0,
    wavelength_um=100.0,
    width_um=10.0,
    n=12,
    refine=False,
):
    """Sweep symmetric two-stage relay time constants (tau1 = tau2 = tau) on a sinusoidal path."""
    import json
    from .geometry import DATA_DIR, load_shell, sine
    from .unified_model import Parameters

    if parameters is None:
        parameters = Parameters(**json.loads((DATA_DIR / "calibration.json").read_text(encoding="utf-8"))["parameters"])
    if shell is None:
        shell = load_shell()
    base = replace(parameters, width_um=float(width_um))
    profile = sine("HMC", float(amplitude_um), float(wavelength_um), shell, base)
    rows = []
    for tau in taus:
        p_tau = replace(base, tau1_min=float(tau), tau2_min=float(tau))
        rows.append(evaluate_deborah_point(profile, p_tau, n=n, refine=refine))
    return pd.DataFrame(rows)
