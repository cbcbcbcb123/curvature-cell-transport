"""Curvature and finite-nucleus-footprint geometry from dual-shell FE constitutive data."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Shell:
    energy: PchipInterpolator
    resultants: PchipInterpolator
    max_curvature: float
    source: str

    def at(self, kappa):
        k = np.clip(np.abs(kappa), 0.0, self.max_curvature)
        return self.energy(k), self.resultants(k)


def shell_from_table(table, name, outer_column):
    controls = table.loc[table["scenario"].eq("control")].copy()
    k = "centre_curvature_per_um"
    u = "nuclear_bending_penalty_n_um"
    # Subtract the group-specific bending-energy baseline; tension retains its preload.
    controls.sort_values("phase_index", inplace=True)
    controls[u] -= controls.groupby("source_channel")[u].transform("first")
    controls.sort_values(k, inplace=True)
    controls[k] = controls[k].round(8)
    unique = controls.groupby(k)[[u, outer_column]].mean()
    # The mesh surrogate has slight near-zero sign noise, and rolls over at the
    # sharpest bend. Keep the measured rollover and record a zero energy floor.
    unique[u] = np.maximum(unique[u], 0)
    return Shell(PchipInterpolator(unique.index, unique[u]), PchipInterpolator(unique.index, unique[outer_column]),
                 float(unique.index.max()), name)


def load_shell(source=None):
    """Load the dual-shell FE constitutive table (default: packaged data/dual_shell_constitutive.csv)."""
    path = DATA_DIR / "dual_shell_constitutive.csv" if source is None else Path(source)
    return shell_from_table(pd.read_csv(path), path.name, "outer_mean_resultant_n_per_um")


@dataclass(frozen=True)
class PathProfile:
    name: str
    period_um: float
    data: np.ndarray
    shape: str
    amplitude_um: float = 0.0
    wavelength_um: float = 0.0

    @property
    def lookup_period(self):
        return -self.period_um if self.shape == "open" else self.period_um


def profile_from_curvature(name, s, curvature_signed, shell, parameters, shape="custom",
                           amplitude_um=0.0, wavelength_um=0.0):
    """Use periodic or open centreline curvature on an equal arclength grid.

    For an open path, select shape='open' and include both endpoints.
    Its endpoint curvatures extend into the chord padding for sensor evaluation.
    """
    s = np.asarray(s, dtype=float)
    signed = np.asarray(curvature_signed, dtype=float)
    if s.ndim != 1 or len(s) < 3 or not np.isfinite(s).all():
        raise ValueError("Supply at least three finite arclength samples as a 1-D array.")
    ds = s[1] - s[0]
    if s.shape != signed.shape or np.any(~np.isfinite(signed)) or s[0] != 0 or not np.allclose(np.diff(s), ds) or ds <= 0:
        raise ValueError("Supply finite curvature on an increasing uniform arclength grid starting at zero.")
    period = s[-1] if shape == "open" else ds * len(s)
    kappa = np.abs(signed)
    turn = turning_over_chord(s, signed, ds, period, parameters.chord_um, shape)
    nuclear_curvature = footprint_mean(s, kappa, ds, parameters.L_n_um, shape)
    energy, nuclear_tension = shell.at(nuclear_curvature)
    denergy = (np.gradient(energy, ds) if shape == "open" else
               (np.roll(energy, -1) - np.roll(energy, 1)) / (2 * ds))
    straight_tension = np.full(len(s), shell.resultants(0.))
    return PathProfile(name, period, np.c_[kappa, turn, energy, denergy, nuclear_tension, signed, straight_tension, nuclear_curvature],
                       shape, amplitude_um, wavelength_um)


def footprint_mean(s, abs_kappa, ds, length, shape):
    """Uniform mean over a finite nucleus aligned with the centreline."""
    if shape == "circle":
        return abs_kappa.copy()
    padding = int(np.ceil(length/(2*ds)))+2
    mode = "edge" if shape == "open" else "wrap"
    padded = np.pad(abs_kappa, padding, mode=mode)
    coord = ds * np.arange(-padding, len(s)+padding)
    q = cumulative_trapezoid(padded, coord, initial=0.)
    return (np.interp(s+length/2, coord, q)-np.interp(s-length/2, coord, q))/length


def turning_over_chord(s, signed, ds, period, chord, shape):
    """Absolute turn between arclength-symmetric endpoints with given Euclidean separation."""
    if shape == "circle":
        argument = abs(signed[0]) * chord / 2
        if argument > 1:
            raise ValueError("The requested chord exceeds the circle diameter.")
        return np.full_like(s, 2 * np.arcsin(argument))
    if shape == "open":
        padding = int(np.ceil(5 * chord / ds))
        extended = np.pad(signed, padding, mode="edge")
        positions = ds * np.arange(-padding, len(s) + padding)
    else:
        repeats = int(np.ceil(4 * chord / period)) + 2
        extended = np.tile(signed, 2 * repeats + 1)
        positions = ds * np.arange(-repeats * len(s), (repeats + 1) * len(s))
    tangent = cumulative_trapezoid(extended, positions, initial=0)
    xy = [cumulative_trapezoid(component(tangent), positions, initial=0) for component in (np.cos, np.sin)]
    integrated = cumulative_trapezoid(np.abs(extended), positions, initial=0)

    def chord_length(delta):
        xy_d = [np.interp(s + delta, positions, q) - np.interp(s - delta, positions, q) for q in xy]
        return np.hypot(*xy_d)

    lo = np.full_like(s, chord / 2)
    hi = lo.copy()
    for _ in range(80):
        need = chord_length(hi) < chord
        if not need.any():
            break
        lo[need] = hi[need]
        hi[need] += chord / 20
    else:
        raise ValueError("A physical chord was not reached within the supported local arc window.")
    for _ in range(25):
        mid = (lo + hi) / 2
        need = chord_length(mid) < chord
        lo = np.where(need, mid, lo)
        hi = np.where(need, hi, mid)
    delta = (lo + hi) / 2
    return np.interp(s + delta, positions, integrated) - np.interp(s - delta, positions, integrated)


def circle(name, curvature, shell, p):
    s = np.linspace(0, 100.0, 128, endpoint=False)
    return profile_from_curvature(name, s, np.full(s.shape, curvature), shell, p, "circle")


def sine(name, amplitude_um, wavelength_um, shell, p, nodes=2048):
    x = np.linspace(0, wavelength_um, 4 * nodes + 1)
    omega = 2 * np.pi / wavelength_um
    yp = amplitude_um * omega * np.cos(omega * x)
    ypp = -amplitude_um * omega**2 * np.sin(omega * x)
    s = cumulative_trapezoid(np.sqrt(1 + yp**2), x, initial=0)
    ds = np.linspace(0, s[-1], nodes, endpoint=False)
    kappa = np.interp(ds, s, ypp / (1 + yp**2)**1.5)
    return profile_from_curvature(name, ds, kappa, shell, p, "sine", amplitude_um, wavelength_um)


def standard_profiles(shell, p, sine_geometry=((100.0, 200.0), (50.0, 100.0))):
    return [circle(name, k, shell, p) for name, k in (("Straight", 0.0), ("R100", .01), ("R50", .02))] + [
        sine(name, *pair, shell, p) for name, pair in zip(("LMC", "HMC"), sine_geometry)]


@njit
def cue(s_n, period, table):
    if period < 0:
        j = min(max(s_n / (-period), 0.), 1.) * (len(table) - 1)
        first = min(int(j), len(table) - 2)
        alpha = j - first
        return table[first] * (1 - alpha) + table[first + 1] * alpha
    j = (s_n % period) * len(table) / period
    first = int(j)
    alpha = j - first
    return table[first] * (1 - alpha) + table[(first + 1) % len(table)] * alpha


def sine_xy(profile, arclength):
    period = profile.period_um
    x = np.linspace(0, profile.wavelength_um, 8193)
    dydx = profile.amplitude_um * 2 * np.pi / profile.wavelength_um * np.cos(2 * np.pi * x / profile.wavelength_um)
    ds = cumulative_trapezoid(np.sqrt(1 + dydx**2), x, initial=0)
    xq = np.interp(np.mod(arclength, period) / period * ds[-1], ds, x)
    xx = xq + np.floor(arclength / period) * profile.wavelength_um
    yy = profile.amplitude_um * np.sin(2 * np.pi * xq / profile.wavelength_um)
    return xx, yy


def chord_step_at(profile, t, s, s_start, t_start, lag):
    period = profile.period_um
    endpoint = round(s[-1] / period) * period
    t0, t1 = np.interp([endpoint - period, endpoint], s, t)
    t_new = t_start + lag
    copy = np.floor((t_new - t0) / (t1 - t0))
    s1 = np.interp(t_new - copy * (t1 - t0), t, s) + copy * period
    x0, y0 = sine_xy(profile, s_start)
    x1, y1 = sine_xy(profile, s1)
    return np.hypot(x1 - x0, y1 - y0)


