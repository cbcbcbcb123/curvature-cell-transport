"""Spatially averaged 0D scalar effective potential and singularity solver for the mechanochemical switch.

The averaged closure integrates the cortical bias across the unit interval.
The midpoint closure evaluates the same bias at x=1/2 for comparison.
"""

from dataclasses import replace
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, least_squares
from scipy.special import expit, logit


K_SCALE = 0.03
K_MAX = 2.0 / 30.0
PARAMETER_WINDOWS = {"B": (0.25, 1.8), "G": (0.15, 1.4)}


@lru_cache(maxsize=1024)
def geometry_state(k, parameters, shell):
    """Constant circle: chord angle exact, bend gradient identically zero."""
    turn = 2 * np.arcsin(min(1.0, 0.5 * parameters.chord_um * k))
    tension = shell.resultants(min(abs(k), shell.max_curvature))
    preload = shell.resultants(0)
    Q = np.exp(-parameters.mu_cap * turn)
    Z_n = parameters.drag_nucleus * (
        1 + parameters.B * parameters.fold_drag * (k / parameters.curvature_ref)**2
    )
    transfer_fraction = Z_n / (parameters.drag_body + Z_n)
    transfer_to_tension = parameters.linc_transfer / (2 * np.pi * parameters.linc_length_um)
    basal = parameters.basal_motor * parameters.push_nN * Q
    active_per_as = parameters.adapt_nN * parameters.G * (1 - Q)**2
    tension_basal = preload + np.sqrt(parameters.B) * (tension - preload)
    z0 = (tension_basal + transfer_to_tension * transfer_fraction * basal
          - parameters.tension_critical) / parameters.tension_width
    beta = transfer_to_tension * transfer_fraction * active_per_as / parameters.tension_width
    contact = -np.expm1(-turn / parameters.wall_contact_turn)
    amplitude = parameters.calcium * contact
    polarization = (
        0.5 * parameters.polarity_gain * parameters.G * parameters.calcium
        * contact * np.tanh(k / 0.001)
    )
    return float(z0), float(beta), float(amplitude), float(polarization)


def sinhc_derivatives(x):
    if abs(x) < 0.015:
        xx = x * x
        return (1 + xx / 6 + xx**2 / 120 + xx**3 / 5040,
                x * (1 / 3 + xx / 30 + xx**2 / 840),
                1 / 3 + xx / 10 + xx**2 / 168 + xx**3 / 6480)
    h, g = np.sinh(x), np.cosh(x)
    return h / x, (x * g - h) / x**2, ((x**2 + 2) * h - 2 * x * g) / x**3


def axial_equilibrium(a, logit_s, k, parameters, shell, closure):
    """Return gate residual and exact first two implicit derivatives of F."""
    z0, beta, amp, pol = geometry_state(k, parameters, shell)
    sigmoid = expit(logit_s)
    s = amp * sigmoid
    slope = amp * sigmoid * (1 - sigmoid)
    denom = 1 - beta * a * slope
    if abs(denom) < 1e-10:
        denom = np.copysign(1e-10, denom)
    sa = slope * beta * s / denom
    za = beta * (s + a * sa)
    saa = (slope * (1 - 2 * sigmoid) * za**2 + 2 * slope * beta * sa) / denom

    h = parameters.hill_order
    hill = expit(h * np.log(a / parameters.coop_half))
    hill_a = h * hill * (1 - hill) / a
    hill_aa = h * hill * (1 - hill) * (h * (1 - 2 * hill) - 1) / a**2
    gate_feedback = parameters.G * parameters.calcium
    nonlinear_assembly = 0.045 + parameters.coop_assembly * hill
    nonlinear_a = parameters.coop_assembly * hill_a
    nonlinear_aa = parameters.coop_assembly * hill_aa
    assembly = parameters.basal_assembly * parameters.basal_motor + gate_feedback * s * nonlinear_assembly
    assembly_a = gate_feedback * (sa * nonlinear_assembly + s * nonlinear_a)
    assembly_aa = gate_feedback * (saa * nonlinear_assembly + 2 * sa * nonlinear_a + s * nonlinear_aa)

    if closure == "spatial_average":
        base, first, second = sinhc_derivatives(pol * s)
        influx = 0.72 * base
        influx_a = 0.72 * first * pol * sa
        influx_aa = 0.72 * (second * (pol * sa)**2 + first * pol * saa)
    else:
        influx, influx_a, influx_aa = 0.72, 0.0, 0.0

    total = influx + 0.64 + 0.62 * assembly
    total_a = influx_a + 0.62 * assembly_a
    total_aa = influx_aa + 0.62 * assembly_aa
    ratio = influx / total
    ratio_a = (influx_a - ratio * total_a) / total
    ratio_aa = (influx_aa - ratio * total_aa - 2 * ratio_a * total_a) / total
    c = (1 - a) * ratio
    c_a = -ratio + (1 - a) * ratio_a
    c_aa = -2 * ratio_a + (1 - a) * ratio_aa
    substrate = 1.15 * (1 - a) - 0.53 * c
    substrate_a = -1.15 - 0.53 * c_a
    substrate_aa = -0.53 * c_aa
    f = assembly * substrate - 1.05 * a
    fa = assembly_a * substrate + assembly * substrate_a - 1.05
    faa = assembly_aa * substrate + 2 * assembly_a * substrate_a + assembly * substrate_aa

    rate_derivatives = np.array([f, fa, faa]) / parameters.tau_A_min
    return logit_s - z0 - beta * a * s, rate_derivatives, s, float(c), float(denom)


def gate_logit(a, k, parameters, shell, preferred_logit=None):
    z0, beta, amp, _ = geometry_state(k, parameters, shell)
    # Gate logit is bracketed exactly because the active tension increment is nonnegative.
    gain = beta * a * amp
    low, high = z0 - 1e-10, z0 + gain + 1e-10
    def equation(z):
        return z - z0 - gain * expit(z)
    if gain <= 4:
        return brentq(equation, low, high, xtol=1e-13)
    offset = 0.5 * np.sqrt(1 - 4 / gain)
    critical = [logit(0.5 - offset), logit(0.5 + offset)]
    grid = [low, *(p for p in critical if low < p < high), high]
    roots = [brentq(equation, lo, hi, xtol=1e-13) for lo, hi in zip(grid[:-1], grid[1:])
             if equation(lo) * equation(hi) <= 0]
    if len(roots) > 1 and preferred_logit is None:
        raise ValueError("A gate branch must be selected for the scalar potential")
    return roots[0] if len(roots) == 1 else min(roots, key=lambda v: abs(v - preferred_logit))


def kappa_bar(k, chord):
    return float(2 * np.arcsin(k * chord / 2) / chord)


def summarize_root(a, k, logit_s, p, shell, closure, plane, expected, starts):
    h, rates, s, c, slope = axial_equilibrium(a, logit_s, k, p, shell, closure)
    record = {
        "plane": plane, "closure": closure, "kappa_local_um_inv": float(k),
        "kappa_bar_um_inv": kappa_bar(k, p.chord_um), "B": float(p.B), "G": float(p.G),
        "axial": float(a), "cortical": c, "monomer": float(1 - a - c), "S2": float(s),
        "gate_logit_residual": float(h), "F_per_min": float(rates[0]),
        "dF_da_per_min": float(rates[1]), "d2F_da2_per_min": float(rates[2]),
        "gate_implicit_Hs": slope, "n_multistart_seeds": starts, "in_requested_control_range": bool(expected),
    }
    if plane == "WT_folds":
        return record

    def local_rates(at_a, at_k, parameter):
        at_p = replace(p, **{plane: parameter})
        return axial_equilibrium(at_a, gate_logit(at_a, at_k, at_p, shell, logit_s), at_k,
                                 at_p, shell, closure)[1]

    control = getattr(p, plane)
    # Check the sign and derivative magnitude at two step sizes independently.
    for step, suffix in [(1e-4, ""), (5e-5, "_check")]:
        d3 = (local_rates(a + step, k, control)[2] - local_rates(a - step, k, control)[2]) / (2 * step)
        hk = step * K_SCALE
        dk = (local_rates(a, k + hk, control)[:2] - local_rates(a, k - hk, control)[:2]) / (2 * hk)
        dp = (local_rates(a, k, control + step)[:2] - local_rates(a, k, control - step)[:2]) / (2 * step)
        record[f"d3F_da3_per_min{suffix}"] = float(d3)
        record[f"unfolding_determinant{suffix}"] = float(np.linalg.det(np.column_stack([dk, dp])))
    return record


def find_singularities(p, shell, closure, plane):
    varying = plane in PARAMETER_WINDOWS
    # Scan the specified controls plus low/high guards to detect roots beyond the figure range.
    control_seeds = {
        "B": (0.02, 0.15, 0.4, 0.95, 1.6, 2.6),
        "G": (0.04, 0.14, 0.26, 0.45, 0.65, 0.98, 1.32, 2.0),
        "WT_folds": (1.0,),
    }[plane]
    k_seeds = (0.005, 0.010, 0.013, 0.016, 0.022, 0.030, 0.046) if varying else (0.011, 0.016, 0.021)
    a_seeds = (0.16, 0.29, 0.47, 0.68) if varying else (0.11, 0.23, 0.36)
    guess_count = len(a_seeds) * len(k_seeds) * len(control_seeds)

    def unpack(z):
        a, k_scaled, logit_s = z[:3]
        return a, k_scaled * K_SCALE, logit_s, replace(p, **{plane: z[3]}) if varying else p

    def residual(z):
        a, k, logit_s, param = unpack(z)
        gate, f, _, _, _ = axial_equilibrium(a, logit_s, k, param, shell, closure)
        scaling = np.array([1.0, 0.22, 0.042]) * param.tau_A_min
        return np.r_[gate, (f * scaling)[:(3 if varying else 2)]]

    lo = [0.04, 0.00005 / K_SCALE, -35.0]
    hi = [0.94, (K_MAX - 1e-6) / K_SCALE, 35.0]
    if varying:
        lo.append(0.001)
        hi.append(4.2)
    found = []
    best = np.inf
    for a0, k0, control0 in product(a_seeds, k_seeds, control_seeds):
        init = replace(p, **{plane: control0}) if varying else p
        z0, beta, amp, _ = geometry_state(k0, init, shell)
        initial_logit = np.clip(z0 + beta * a0 * amp * expit(z0), -34, 34)
        guess = [a0, k0 / K_SCALE, initial_logit] + ([control0] if varying else [])
        fit = least_squares(residual, guess, bounds=(lo, hi),
                            ftol=1e-12, gtol=1e-12, xtol=1e-12, max_nfev=115)
        error = np.max(np.abs(fit.fun))
        best = min(best, error)
        if error > 2e-9 or any(np.linalg.norm(old - fit.x) < 2e-5 for old in found):
            continue
        a, k, logit_s, p_at = unpack(fit.x)
        gate, rates, s, c, gate_slope = axial_equilibrium(a, logit_s, k, p_at, shell, closure)
        if not (min(a, c, 1 - a - c, s) > 0 and gate_slope > 0):
            continue
        found.append(fit.x)

    results = []
    for root in sorted(found, key=lambda z: z[1]):
        a, k, logit_s, param = unpack(root)
        bounds = PARAMETER_WINDOWS.get(plane)
        in_range = bounds is None or bounds[0] <= getattr(param, plane) <= bounds[1]
        try:
            record = summarize_root(a, k, logit_s, param, shell, closure, plane, in_range, guess_count)
        except ValueError:
            # The local gate branch would require additional sheet tracking at this root.
            continue
        if not varying or (abs(record["d3F_da3_per_min"]) > 1e-4 and abs(record["unfolding_determinant"]) > 1e-5):
            results.append(record)
    return results, {"starts": guess_count, "minimum_scaled_equation_residual": float(best),
                     "parameter_search_bounds": [lo[-1], hi[-1]] if varying else None,
                     "kappa_search_um_inv": [0.00005, K_MAX - 1e-6]}


def potential_example(p, shell, folds, closure):
    """Tabulate equilibrium potential values inside the two leading scalar folds."""
    if len(folds) < 2:
        return None
    k = (folds[0]["kappa_local_um_inv"] + folds[1]["kappa_local_um_inv"]) / 2

    def evaluate(a):
        return axial_equilibrium(a, gate_logit(a, k, p, shell), k, p, shell, closure)[1]

    search = np.linspace(0.0001, 0.9999, 161)
    values = np.array([evaluate(a)[0] for a in search])
    roots = []
    for lo, hi, v0, v1 in zip(search[:-1], search[1:], values[:-1], values[1:]):
        if v0 * v1 < 0:
            a = brentq(lambda x: evaluate(x)[0], lo, hi, xtol=1e-13)
            potential, quadrature_error = quad(lambda x: -evaluate(x)[0], 0.0001, a, epsabs=1e-12)
            roots.append({
                "axial": float(a), "V_per_min": float(potential),
                "V_second_per_min": float(-evaluate(a)[1]), "quadrature_error": float(quadrature_error),
            })
    return {"kappa_local_um_inv": float(k), "kappa_bar_um_inv": kappa_bar(k, p.chord_um),
            "reference_axial": 0.0001, "stationary_potential_points": roots, "closure": closure}


def check_reduction(p, shell):
    from .geometry import circle
    from .unified_model import mechanical_state, reactions, steady_extension

    max_gate_error, max_reaction_error, max_derivative_error = 0., 0., 0.
    sites, weights = np.polynomial.legendre.leggauss(20)
    sites, weights = (sites + 1) / 2, weights / 2
    for k, a in product((0.011, 0.015, 0.019, 0.031), (0.11, 0.28, 0.5)):
        closure = "spatial_average"
        z = gate_logit(a, k, p, shell)
        _, values, s, c, _ = axial_equilibrium(a, z, k, p, shell, closure)
        frozen_geom = circle("0D check", k, shell, p).data[0]
        packed = p.packed()
        extension = steady_extension(frozen_geom, packed, a, s)
        mech = mechanical_state(frozen_geom, packed, a, extension, s)
        rc, ra, _ = np.asarray([
            reactions(c, a, 1 - a - c, s, mech[5], x, packed, np.tanh(k / 0.001))
            for x in sites
        ]).T @ weights
        max_gate_error = max(max_gate_error, abs(mech[2] - s), abs(mech[0] - mech[1]))
        max_reaction_error = max(max_reaction_error, abs(rc), abs(ra - values[0]))
        ha = 1e-5
        right = axial_equilibrium(a + ha, gate_logit(a + ha, k, p, shell), k, p, shell, closure)[1]
        left = axial_equilibrium(a - ha, gate_logit(a - ha, k, p, shell), k, p, shell, closure)[1]
        max_derivative_error = max(max_derivative_error,
                                   float(np.max(abs((right[:2] - left[:2]) / (2 * ha) - values[1:]))))
    if max_gate_error > 1e-11 or max_reaction_error > 1e-11 or max_derivative_error > 1e-6:
        raise RuntimeError("0D force/reaction/derivative cross-check failed")
    return {"cases": 12, "max_mechanical_gate_or_velocity_residual": float(max_gate_error),
            "max_quadrature_reaction_residual": float(max_reaction_error),
            "max_a_derivative_finite_difference_error": max_derivative_error}


def run_zero_dimensional(calibration_path=None):
    import json
    from pathlib import Path
    from .geometry import DATA_DIR, load_shell
    from .unified_model import Parameters

    cal_file = DATA_DIR / "calibration.json" if calibration_path is None else Path(calibration_path)
    parameters = Parameters(**json.loads(cal_file.read_text(encoding="utf8"))["parameters"])
    shell = load_shell()
    results = {"cusps": [], "WT_folds": [], "search": {}, "potential": [],
               "frozen_rhs_crosscheck": check_reduction(parameters, shell)}
    for closure in ("spatial_average", "midpoint"):
        for plane in ("WT_folds", "B", "G"):
            roots, check = find_singularities(parameters, shell, closure, plane)
            results["search"][f"{closure}_{plane}"] = check
            results["WT_folds" if plane == "WT_folds" else "cusps"].extend(roots)
            if plane == "WT_folds":
                demo = potential_example(parameters, shell, roots, closure)
                if demo:
                    results["potential"].append(demo)
    return results
