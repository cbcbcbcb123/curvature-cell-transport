"""Full-space zero-flux finite-volume (n = 24) pseudo-arclength continuation and Jacobian spectrum solver."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import eigvals, svd, svdvals
from scipy.optimize import brentq, root
from numba import njit
from threadpoolctl import threadpool_limits

from .geometry import DATA_DIR, circle, load_shell
from .phase_atlas import KAPPA_SCALE
from .unified_model import (
    BASAL, CALCIUM, COOP, DA, DC, DG, G, HALF, HILL, MOTOR, POL, T1, T2, TA,
    WIDTH, Parameters, mechanical_state, reactions, rhs, steady_extension,
)

N = 24
N_STATE = 2 * N + 1
MAX_K = 2 / 30
REQUIRED = (5., 5.5, 5.911, 6., 6.5, 7., 7.5, 8., 8.318, 9., 10., 11., 12.)
SPECIAL = (5.91, 8.3184)
RES_TOL = 1e-11
STAB_TOL = 1e-8


def theta30(k):
    return 2 * np.arcsin(np.clip(15 * k, -1., 1.))


@njit
def embedded_monomer(c, a, p):
    """Exact steady total-flux closure plus unit total mass."""
    cm, am = np.mean(c), np.mean(a)
    return 1 - cm - am + p[DC]/p[DG]*(cm-c) + p[DA]/p[DG]*(am-a)


@njit
def reduced_steady(state, geo, p):
    c, a, s = state[:N], state[N:2*N], state[2*N]
    g = embedded_monomer(c, a, p)
    extension = steady_extension(geo, p, np.mean(a), s)
    ms = mechanical_state(geo, p, np.mean(a), extension, s)
    out = np.empty(N_STATE)
    h2 = (p[WIDTH]/N)**2
    side = np.tanh(geo[5]/.001)
    for i in range(N):
        left, right = max(0, i-1), min(N-1, i+1)
        rc, ra, _ = reactions(c[i], a[i], g[i], s, ms[5], (i+.5)/N, p, side)
        out[i] = p[TA]*(rc+p[DC]*(c[left]-2*c[i]+c[right])/h2)
        out[N+i] = p[TA]*(ra+p[DA]*(a[left]-2*a[i]+a[right])/h2)
    out[-1] = ms[2]-s
    return out


@njit
def rx_derivatives(c, a, g, signal, contact, x, p, side):
    """Derivatives of the frozen local reactions with respect to c,a,g,S2."""
    ag = max(a, 0.)
    h = p[HALF]**p[HILL]
    den = h+ag**p[HILL]
    fb = ag**p[HILL]/den
    fb_prime = p[HILL]*h*ag**(p[HILL]-1)/den**2
    gated = p[G]*p[CALCIUM]*signal
    assembly = p[BASAL]*p[MOTOR]+gated*(.045+p[COOP]*fb)
    ass_a = gated*p[COOP]*fb_prime
    ass_s = p[G]*p[CALCIUM]*(.045+p[COOP]*fb)
    loc = p[POL]*p[G]*p[CALCIUM]*contact*side*(.5-x)
    pol = .72*np.exp(loc*signal)
    ca, ga = .62*c, 1.15*g
    dc = np.array((-.64-.62*assembly, -ca*ass_a, pol,
                   pol*loc*g-ca*ass_s))/p[TA]
    da = np.array((.62*assembly, (ca+ga)*ass_a-1.05, 1.15*assembly,
                   (ca+ga)*ass_s))/p[TA]
    return dc, da


@njit
def closed_gate(a, s, geo, p):
    ext = steady_extension(geo, p, a, s)
    return mechanical_state(geo, p, a, ext, s)[2]


@njit
def reduced_jac(state, geo, p):
    c, a, s = state[:N], state[N:2*N], state[2*N]
    g = embedded_monomer(c, a, p)
    am = np.mean(a)
    extension = steady_extension(geo, p, am, s)
    ms = mechanical_state(geo, p, am, extension, s)
    out = np.zeros((N_STATE, N_STATE))
    h2 = (p[WIDTH]/N)**2
    side = np.tanh(geo[5]/.001)
    gc, ga = p[DC]/p[DG], p[DA]/p[DG]
    for i in range(N):
        left, right = max(0, i-1), min(N-1, i+1)
        dc, da = rx_derivatives(c[i], a[i], g[i], s, ms[5], (i+.5)/N, p, side)
        for j in range(2):
            derivatives = dc if j == 0 else da
            row = j*N+i
            out[row, :N] = derivatives[2]*(gc-1)/N
            out[row, N:2*N] = derivatives[2]*(ga-1)/N
            out[row, i] += derivatives[0]-gc*derivatives[2]
            out[row, N+i] += derivatives[1]-ga*derivatives[2]
            out[row, -1] = derivatives[3]
            diffusion = p[DC+j]/h2
            out[row, j*N+left] += diffusion
            out[row, j*N+i] -= 2*diffusion
            out[row, j*N+right] += diffusion
    out *= p[TA]
    d = 2e-6
    out[-1, N:2*N] = (closed_gate(am+d,s,geo,p)-closed_gate(am-d,s,geo,p))/(2*d*N)
    out[-1, -1] = (closed_gate(am,s+d,geo,p)-closed_gate(am,s-d,geo,p))/(2*d)-1
    return out


@njit
def mechanics_relative(a, extension, s1, s2, geo, p):
    ms = mechanical_state(geo, p, a, extension, s2)
    return np.array((ms[0]-ms[1], (ms[2]-s1)/p[T1], (s1-s2)/p[T2]))


@njit
def dynamics_jac(state, geo, p):
    """Jacobian in the co-moving frame before projecting total mass."""
    c, a, s = state[:N], state[N:2*N], state[2*N]
    g = embedded_monomer(c, a, p)
    am = np.mean(a)
    ext = steady_extension(geo, p, am, s)
    ms = mechanical_state(geo, p, am, ext, s)
    mat = np.zeros((3+3*N, 3+3*N))
    d = 2e-6
    mat[:3, 0] = (mechanics_relative(am,ext+d,s,s,geo,p)
                   - mechanics_relative(am,ext-d,s,s,geo,p))/(2*d)
    mat[1, 1] = -1/p[T1]
    mat[2, 1] = 1/p[T2]
    mat[:3, 2] = (mechanics_relative(am,ext,s,s+d,geo,p)
                   - mechanics_relative(am,ext,s,s-d,geo,p))/(2*d)
    angle_a = (mechanics_relative(am+d,ext,s,s,geo,p)
               - mechanics_relative(am-d,ext,s,s,geo,p))/(2*d*N)
    for i in range(N):
        mat[:3, 3+N+i] = angle_a
    h2 = (p[WIDTH]/N)**2
    side = np.tanh(geo[5]/.001)
    for i in range(N):
        left, right = max(0,i-1), min(N-1,i+1)
        dc, da = rx_derivatives(c[i], a[i], g[i], s, ms[5], (i+.5)/N, p, side)
        dg = -dc-da
        for j in range(3):
            derivatives = dc if j == 0 else da if j == 1 else dg
            start = 3+j*N
            mat[start+i, 2] = derivatives[3]
            for z in range(3):
                mat[start+i, 3+z*N+i] = derivatives[z]
            diffusion = p[DC+j]/h2
            mat[start+i, start+left] += diffusion
            mat[start+i, start+i] -= 2*diffusion
            mat[start+i, start+right] += diffusion
    # Eliminate the last monomer coordinate by g[-1] = N - sum(other pools).
    result = mat[:-1, :-1].copy()
    for i in range(3, result.shape[1]):
        result[:, i] -= mat[:-1, -1]
    return result


@njit
def full_state(state, geo, p):
    c, a, s = state[:N], state[N:2*N], state[2*N]
    ext = steady_extension(geo, p, np.mean(a), s)
    return np.concatenate((np.array((ext, 0., s, s)), c, a, embedded_monomer(c, a, p)))


def raw_full_rhs(y, geo, p):
    rates = rhs(y, 100., np.stack((geo, geo)), p, N)
    return np.r_[rates[0]-rates[1], rates[2:]]


def full_tangent_rhs(y, geo, p):
    ext, s1, s2 = y[:3]
    state = np.r_[ext, 0., s1, s2, y[3:], N-y[3:].sum()]
    return raw_full_rhs(state, geo, p)[:-1]


class Problem:
    def __init__(self, width, parameters, shared_geometry):
        self.width = width
        self.p = replace(parameters, width_um=width).packed()
        self.geometry = shared_geometry
        self.max_fixed_rhs = 0.
        self.max_stability_rhs = 0.
        self.fixed_solves = 0
        self.stability_solves = 0

    def geo(self, k):
        return self.geometry(float(k))

    def f(self, z):
        return reduced_steady(z[:-1], self.geo(z[-1]*KAPPA_SCALE), self.p)

    def Jx(self, z):
        return reduced_jac(z[:-1], self.geo(z[-1]*KAPPA_SCALE), self.p)

    def jac(self, z):
        dk_scaled = 2e-6
        hi, lo = z.copy(), z.copy()
        hi[-1] = min(MAX_K/KAPPA_SCALE, z[-1]+dk_scaled)
        lo[-1] = max(0., z[-1]-dk_scaled)
        return np.column_stack((self.Jx(z), (self.f(hi)-self.f(lo))/(hi[-1]-lo[-1])))

    def state_ok(self, z):
        if not np.isfinite(z).all() or not -1e-12 <= z[-1]*KAPPA_SCALE <= MAX_K+1e-12:
            return False
        if not -1e-10 <= z[-2] <= 1.+1e-10:
            return False
        return full_state(z[:-1], self.geo(z[-1]*KAPPA_SCALE), self.p)[4:].min() > 0.

    def fixed(self, k, seed):
        geo = self.geo(k)
        equ = lambda x: reduced_steady(x, geo, self.p)
        jac = lambda x: reduced_jac(x, geo, self.p)
        ans = root(equ, seed, jac=jac, tol=5e-11, options={"maxfev":100})
        z = np.r_[ans.x, k/KAPPA_SCALE]
        if self.state_ok(z) and np.linalg.norm(equ(ans.x), np.inf) < 1e-10:
            y = full_state(z[:-1],geo,self.p)
            residual = float(np.linalg.norm(raw_full_rhs(y,geo,self.p),np.inf))
            if residual < RES_TOL:
                self.max_fixed_rhs = max(self.max_fixed_rhs,residual)
                self.fixed_solves += 1
                return z

    def traces_direction(self, start, direction, ds_max):
        # Border the rectangular continuation Jacobian by one transverse row.
        _, _, vt = svd(self.jac(start), full_matrices=True, check_finite=False)
        tangent = vt[-1]
        if tangent[-1]*direction < 0:
            tangent = -tangent
        path = [start]
        ds = ds_max*.5
        for _ in range(1800):
            guess = path[-1]+ds*tangent
            k = guess[-1]*KAPPA_SCALE
            if k < 0. or k > MAX_K:
                target = float(np.clip(k, 0., MAX_K))
                end = self.fixed(target, guess[:-1])
                if end is not None and np.linalg.norm(end-path[-1]) <= 2.2*ds:
                    if np.linalg.norm(end-path[-1]) > 1e-9:
                        path.append(end)
                    return np.array(path), "boundary"
                ds *= .45
            else:
                eq = lambda z: np.r_[self.f(z), (z-guess)@tangent]
                jac = lambda z: np.vstack((self.jac(z), tangent))
                ans = root(eq, guess, jac=jac, tol=4e-11, options={"maxfev":50})
                distance = np.linalg.norm(ans.x-guess)
                if (distance < .5*ds and self.state_ok(ans.x)
                        and np.linalg.norm(eq(ans.x), np.inf) < 1e-10):
                    tangent = ans.x-path[-1]
                    tangent /= np.linalg.norm(tangent)
                    path.append(ans.x)
                    if len(path)>20 and np.linalg.norm(ans.x-start) < .78*ds:
                        return np.array(path), "closed_loop"
                    ds = max(.001, ds*.7) if distance > .17*ds else min(ds_max, ds*1.24)
                    continue
                ds *= .45
            if ds < 3e-5:
                return np.array(path), "corrector_stalled"
        return np.array(path), "point_cap"

    def trace(self, start, ds_max):
        forward, reason = self.traces_direction(start, 1, ds_max)
        if reason == "closed_loop":
            return np.vstack((forward, forward[0])), [reason]
        backward, reverse_reason = self.traces_direction(start, -1, ds_max)
        if reverse_reason == "closed_loop":
            return np.vstack((backward, backward[0])), [reverse_reason]
        return np.vstack((backward[:0:-1], forward)), [reverse_reason, reason]

    def stability(self, z):
        geo = self.geo(z[-1]*KAPPA_SCALE)
        y = full_state(z[:-1], geo,self.p)
        spectrum = eigvals(dynamics_jac(z[:-1], geo, self.p), check_finite=False)
        peak = spectrum[np.real(spectrum).argmax()]
        fold_eigen = spectrum[np.abs(spectrum).argmin()]
        res = np.linalg.norm(raw_full_rhs(y, geo, self.p), np.inf)
        if res >= RES_TOL:
            raise RuntimeError(f"RHS residual {res:.5g} at W={self.width}, k={z[-1]*KAPPA_SCALE}")
        self.max_stability_rhs = max(self.max_stability_rhs,float(res))
        self.stability_solves += 1
        return peak, fold_eigen, res, float(y[4:].min()), abs(y[4:].mean()*3-1.)

    def fold(self, z):
        def augmented(x):
            j = self.Jx(x)
            # The smallest singular value vanishes at a simple fold.
            sg = np.linalg.slogdet(j)[0]*svdvals(j, check_finite=False)[-1]
            return np.r_[self.f(x),sg]

        ans = root(augmented,z,tol=3e-10,options={"maxfev":350})
        zz = ans.x
        if not self.state_ok(zz) or np.linalg.norm(augmented(zz),np.inf) > 1e-9:
            raise RuntimeError(f"Fold corrector failed at W={self.width}, k={z[-1]*KAPPA_SCALE}")
        jac = self.jac(zz)
        u, s, v = svd(jac[:, :-1], check_finite=False)
        eps = 1e-4
        delta = eps * np.r_[v[-1], 0.]
        second = (self.f(zz+delta)-2*self.f(zz)+self.f(zz-delta))/eps**2
        return zz, float(abs(u[:,-1]@jac[:,-1])), float(abs(u[:,-1]@second)), float(s[-2])


def patterned_start(c, a, s, amplitude=0.):
    grid = (np.arange(N)+.5)/N
    return np.r_[np.full(N,c), a+amplitude*np.cos(np.pi*grid),s]


SEED_PARAMETERS = (
        (.49,.077,.015,0.),(.45,.115,.36,0.),(.41,.16,.34,0.),
        (.36,.24,.23,0.),(.31,.30,.20,0.),(.28,.36,.20,0.),
        (.23,.45,.25,0.),(.17,.55,.4,0.),(.12,.65,.58,0.),
        (.055,.80,.85,0.),(.18,.43,.37,.20),(.18,.43,.37,-.20),
        (.30,.28,.28,.18),(.30,.28,.28,-.18),
        (.36,.22,.26,.17),(.36,.22,.26,-.17),
)
SEEDS = [patterned_start(*values) for values in SEED_PARAMETERS]


def near_path(z, paths, tolerance=.008):
    for path in paths:
        a, b = path[:-1], path[1:]
        segment = b-a
        denom = np.einsum("ij,ij->i",segment,segment)
        dot = np.einsum("ij,ij->i",z-a,segment)
        fraction = np.clip(np.divide(dot,denom,out=np.zeros_like(dot),where=denom>0),0.,1.)
        if len(a) and np.min(np.linalg.norm(a+fraction[:,None]*segment-z,axis=1)) < tolerance:
            return True
    return False


def unique_roots(problem, k, seeds):
    roots = []
    for seed in seeds:
        q = problem.fixed(k,seed)
        if q is not None and not any(np.linalg.norm(q-other) < 2e-6 for other in roots):
            roots.append(q)
    return roots


def at_k_seeds(path, k):
    coord = path[:, -1]*KAPPA_SCALE
    for i in np.flatnonzero((coord[:-1]-k)*(coord[1:]-k) <= 0):
        if coord[i+1] == coord[i]:
            continue
        f = (k-coord[i])/(coord[i+1]-coord[i])
        yield (1-f)*path[i, :-1]+f*path[i+1, :-1]


def nearest_path_seeds(paths, k, maximum=8):
    trial = []
    for path in paths:
        for seed in at_k_seeds(path,k):
            trial.append(seed)
        near = path[np.abs(path[:,-1]*KAPPA_SCALE-k).argmin(), :-1]
        if not any(np.linalg.norm(near-s) < .05 for s in trial):
            trial.append(near)
    return trial[:maximum]


def fold_candidates(path):
    k = path[:,-1]
    for i in np.flatnonzero(np.diff(k)[:-1]*np.diff(k)[1:] < 0)+1:
        yield i, int(np.sign(k[i]-k[i-1]))


def fixed_brackets(paths, k):
    return [seed for path in paths for seed in at_k_seeds(path, k)]


def audit_jac(problem,z):
    geo = problem.geo(z[-1]*KAPPA_SCALE)
    y = full_state(z[:-1],geo,problem.p)
    x = np.r_[y[0],y[2:-1]]
    h = 5e-6
    eye = np.eye(len(x))*h
    fd = np.column_stack([(full_tangent_rhs(x+e,geo,problem.p)-full_tangent_rhs(x-e,geo,problem.p))/(2*h)
                          for e in eye])
    ans = dynamics_jac(z[:-1],geo,problem.p)
    e = eigvals(ans)
    f = eigvals(fd)
    return {
        "max_abs_jacobian_entry_difference": float(np.max(np.abs(fd-ans))),
        "max_real_eigenvalue_difference": float(abs(np.real(e).max()-np.real(f).max())),
    }


def model_row(problem, z, branch, index):
    eig, near, residual, density, mass = problem.stability(z)
    k = z[-1]*KAPPA_SCALE
    return dict(width_um=problem.width, branch=branch, arc_index=index,
                kappa_local_um_inv=k, kappa_bar_um_inv=theta30(k)/30., theta30_rad=theta30(k),
                cortex_mean=z[:N].mean(), axial_mean=z[N:2*N].mean(), S2=z[-2],
                max_real_eigenvalue=eig.real, dominant_eigenvalue_imag=eig.imag,
                fold_eigenvalue_real=near.real, fold_eigenvalue_imag=near.imag,
                stable=bool(eig.real < -STAB_TOL), max_rhs_residual=residual,
                min_density=density, mass_residual=mass)


def classify_intervals(problem, paths, folds, other_crossings, endpoint_samples):
    boundaries = np.array(sorted({0.,MAX_K,*[f["kappa_local_um_inv"] for f in folds],*other_crossings}))
    rows = []
    endpoint_counts = []
    for k in (0.,MAX_K):
        roots = unique_roots(problem,k,[*fixed_brackets(paths,k),*SEEDS])
        endpoint_counts.append((len(roots),sum(problem.stability(z)[0].real < -STAB_TOL for z in roots)))
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        mid = (lo+hi)/2
        seeds = fixed_brackets(paths,mid)
        roots = unique_roots(problem,mid,[*seeds,*SEEDS])
        if not roots:
            raise RuntimeError(f"No fixed-point root at W={problem.width}, k={mid}")
        expected = endpoint_counts[0][0]+sum(
            2 if f["fold_direction"]=="minimum" else -2
            for f in folds if f["kappa_local_um_inv"] < mid
        )
        if len(roots)!=expected:
            raise RuntimeError(f"Width={problem.width}, k={mid}: expected {expected} roots by "
                               f"fold parity, resolved {len(roots)}")
        if any(not near_path(z,paths) for z in roots):
            raise RuntimeError(f"Untraced root at W={problem.width}, k={mid}")
        stable = sorted((z for z in roots if problem.stability(z)[0].real < -STAB_TOL),
                        key=lambda z: z[N:2*N].mean())
        # OFF and ON are assigned after finding the branch connection at the domain ends.
        rows.append(dict(width_um=problem.width,kappa_local_lo_um_inv=lo,kappa_local_hi_um_inv=hi,
                         kappa_bar_lo_um_inv=theta30(lo)/30.,kappa_bar_hi_um_inv=theta30(hi)/30.,
                         n_roots=len(roots),n_stable=len(stable),
                         stable_axial_means=";".join(f"{z[N:2*N].mean():.12g}" for z in stable),
                         stable_S2=";".join(f"{z[-2]:.12g}" for z in stable),
                         _states=stable))
    endpoint_path = paths[0]
    # The open component is followed from the straight state to the circle limit.
    # Its end-adjacent stable segments define OFF and ON without a signal cutoff.
    unstable = np.flatnonzero([not r["stable"] for r in endpoint_samples])
    if not len(unstable) or not np.isclose(endpoint_path[0,-1]*KAPPA_SCALE,0.) or not np.isclose(
            endpoint_path[-1,-1]*KAPPA_SCALE,MAX_K):
        raise RuntimeError(f"Cannot resolve endpoint branch labels at W={problem.width}")
    off_path = endpoint_path[:unstable[0]+1]
    on_path = endpoint_path[unstable[-1]:]
    for row in rows:
        stable = row.pop("_states")
        match len(stable):
            case 0:
                phase = "No stable equilibrium"
            case 1:
                if near_path(stable[0],[off_path],tolerance=.013):
                    phase = "Monostable OFF"
                elif near_path(stable[0],[on_path],tolerance=.013):
                    phase = "Monostable ON"
                else:
                    phase = "Monostable intermediate"
            case 2:
                phase = "Bistable"
            case 3:
                phase = "Tristable"
            case _:
                phase = "Multistable"
        row["phase"] = phase
    return rows, endpoint_counts


def extra_crossings(problem, path, samples, branch_folds):
    crossings = []
    for i,(left,right) in enumerate(zip(samples[:-1],samples[1:])):
        fl,fr = left["max_real_eigenvalue"], right["max_real_eigenvalue"]
        if fl*fr >= 0.:
            continue
        # A real sign change on the same local sheet is already represented by the fold.
        if any(abs(f["arc_index"]-i)<=1 and f["max_real_eigenvalue"] < STAB_TOL
               for f in branch_folds):
            if max(abs(left["dominant_eigenvalue_imag"]),abs(right["dominant_eigenvalue_imag"])) < 1e-7:
                continue
        a,b = path[i:i+2]
        ka,kb = a[-1]*KAPPA_SCALE,b[-1]*KAPPA_SCALE
        if ka==kb:
            continue

        def max_eig(k):
            q = problem.fixed(k,(a[:-1]*(kb-k)+b[:-1]*(k-ka))/(kb-ka))
            if q is None:
                raise RuntimeError(f"Could not resolve stability crossing at W={problem.width}, k={k}")
            return problem.stability(q)[0].real
        try:
            location = brentq(max_eig,min(ka,kb),max(ka,kb),xtol=2e-12)
        except ValueError as error:
            raise RuntimeError(f"Fold or Hopf branch mismatch at W={problem.width}, between {ka} and {kb}") from error
        if not any(abs(location-f["kappa_local_um_inv"]) < 4e-8 for f in branch_folds):
            crossings.append(location)
    return crossings


def run_width(problem, ds, scan_step, previous_paths, refinement):
    paths, outcomes, branch_rows, scan_rows, folds, extra = [], [], [], [], [], []
    def trace_missing(z):
        if near_path(z,paths):
            return
        path,reasons = problem.trace(z,ds)
        if len(path)<4 or any(r not in {"boundary","closed_loop"} for r in reasons):
            raise RuntimeError(f"Unresolved component at W={problem.width}, k={z[-1]*KAPPA_SCALE}: {reasons}")
        paths.append(path)
        outcomes.append(reasons)

    # Establish the endpoint-connected component before scanning fixed curvature.
    for k in (0.,MAX_K):
        for z in unique_roots(problem,k,SEEDS):
            trace_missing(z)
    anchor = np.unique(np.r_[np.arange(0.,.0400001,scan_step),
                             .04,.045,.05,.055,.06,MAX_K,.0122,.0123,.0124,.015,.01624])
    if problem.width>=8.8:
        anchor = np.unique(np.r_[anchor,.01249,.01255,.01266,.01268,.01275,.013])
    if refinement:
        # Continuation is re-seeded at changes of direction from the adjacent width,
        # in addition to independent seeds at every anchor.
        anchor = np.unique(np.r_[anchor,[
            path[i,-1]*KAPPA_SCALE for path in previous_paths
            for i,_ in fold_candidates(path)]])
    for k in anchor:
        seeds = fixed_brackets(paths,k)+nearest_path_seeds(previous_paths,k)+SEEDS
        check = unique_roots(problem,k,seeds)
        for z in check:
            trace_missing(z)
        scan_rows.append(dict(width_um=problem.width,kappa_local_um_inv=k,
                              fixed_width_root_count=len(check),n_seed_attempts=len(seeds)))
        if not check:
            raise RuntimeError(f"Empty multistart slice at W={problem.width}, k={k}")

    cusp_paths = []
    endpoint_samples = None
    for branch,path in enumerate(paths):
        samples = [model_row(problem,z,branch,j) for j,z in enumerate(path)]
        if branch==0:
            endpoint_samples = samples
        corrected = path.copy()
        branch_rows.extend(samples)
        branch_folds = []
        for i,direction in fold_candidates(path):
            z,transverse,quadratic,second_sv = problem.fold(path[i])
            corrected[i] = z
            f = model_row(problem,z,branch,i)
            f.update(fold_direction="maximum" if direction>0 else "minimum",
                     transverse_abs=transverse,quadratic_abs=quadratic,second_singular_value=second_sv)
            if min(transverse,quadratic,second_sv) < 1e-7 or np.hypot(
                f["fold_eigenvalue_real"],f["fold_eigenvalue_imag"]) > 1e-7:
                raise RuntimeError(f"Degenerate/unverified fold: {f}")
            if not any(abs(g["kappa_local_um_inv"]-f["kappa_local_um_inv"])<5e-9
                       and abs(g["axial_mean"]-f["axial_mean"])<1e-6 for g in folds):
                folds.append(f)
                branch_folds.append(f)
        cusp_paths.append(corrected)
        extra.extend(extra_crossings(problem,path,samples,branch_folds))
    folds.sort(key=lambda f: f["kappa_local_um_inv"])
    for i,f in enumerate(folds,1):
        f["fold_index"] = i
    intervals,endpoints = classify_intervals(problem,cusp_paths,folds,extra,endpoint_samples)
    return paths, folds, intervals, branch_rows, scan_rows, dict(
        width_um=problem.width, n_folds=len(folds), n_components=len(paths),
        component_endpoint_status=outcomes, width_min_kappa_local=0., width_max_kappa_local=MAX_K,
        equilibrium_samples=len(branch_rows), multistart_anchors=len(anchor),
        stability_crossings_beyond_folds=extra, endpoint_n_roots_n_stable=endpoints,
        max_rhs_residual=max(problem.max_fixed_rhs,problem.max_stability_rhs),
        max_fixed_root_rhs_residual=problem.max_fixed_rhs,
        max_stability_state_rhs_residual=problem.max_stability_rhs,
        fixed_root_solve_acceptances=problem.fixed_solves,
        states_with_stability_assessment=problem.stability_solves,
        min_density=min(r["min_density"] for r in [*branch_rows,*folds]),
        max_abs_total_mass_residual=max(r["mass_residual"] for r in [*branch_rows,*folds]),
        interval_phase_counts=dict(Counter(r["phase"] for r in intervals)),
    )


def trace_width_curve(width_um, parameters=None, shell=None, ds_max=0.026, scan_step=0.001):
    """Run full-space zero-flux FVM pseudo-arclength continuation at a fixed channel width.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame, dict]
        (branches_df, folds_df, intervals_df, audit_dict)
    """
    if parameters is None:
        parameters = Parameters(**json.loads((DATA_DIR / "calibration.json").read_text(encoding="utf-8"))["parameters"])
    if shell is None:
        shell = load_shell()

    @lru_cache(maxsize=4096)
    def geo(k):
        return circle("FVM", float(np.clip(k, 0.0, MAX_K)), shell, parameters).data[0]

    problem = Problem(float(width_um), parameters, geo)
    errors = []
    with threadpool_limits(limits=1):
        for arc_step, step in ((ds_max, scan_step), (0.014, 0.0005), (0.006, 0.00025)):
            try:
                paths, folds, intervals, branch_rows, scan_rows, info = run_width(
                    problem, arc_step, step, [], False
                )
            except RuntimeError as error:
                errors.append(str(error))
            else:
                break
        else:
            raise RuntimeError(" | ".join(errors))
    info["corrector_retry_messages"] = errors
    info["n_scan_anchors"] = len(scan_rows)
    return pd.DataFrame(branch_rows), pd.DataFrame(folds), pd.DataFrame(intervals), info
