"""Nonlinear conservative spatial profiles and pseudo-arclength continuation."""
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_bvp
from scipy.optimize import brentq, root

from .geometry import DATA_DIR, circle
from .unified_model import DC, DA, DG, WIDTH, mechanical_state, reactions, steady_extension

HERE = Path.cwd() / "outputs" / "phase_atlas"
BVP_TOL = 5e-8
ROOT_TOL = 3e-7
KAPPA_SCALE = .03


def signal_roots(geometry, p, abar):
    """Back-substitution for S1=S2=gate in the steady mechanical closure."""
    def closing(signal):
        ext = steady_extension(geometry, p, abar, signal)
        return mechanical_state(geometry, p, abar, ext, signal)[2] - signal

    grid = np.linspace(0, 1, 41)
    values = np.array([closing(s) for s in grid])
    found = list(grid[np.abs(values) < 1e-12])
    for j in np.flatnonzero(values[1:] * values[:-1] < 0):
        found.append(brentq(closing, grid[j], grid[j + 1], xtol=2e-12))
    return sorted(set(found))


def solve_profile(cbar, abar, geometry, p, signal=None, *, extension=None, tol=BVP_TOL, seed=None):
    """Solve the constrained nonlinear RD profiles at specified closed-pool means.

    The two residuals are the spatially uniform mean reaction rates. The
    monomer profile follows from zero flux of total mass and its required mean.
    The *same* kinetics as the time integrator are used. No kinetic terms are
    linearized in the BVP; only its numerical Newton Jacobian is differenced.
    """
    mbar = 1 - cbar - abar
    if min(cbar, abar, mbar) <= 0:
        raise ValueError("Pool means must lie inside the unit simplex")
    if signal is None:
        choices = signal_roots(geometry, p, abar)
        if not choices:
            raise RuntimeError("No steady signal closure in [0, 1]")
        signal = choices[-1]
    extension = steady_extension(geometry, p, abar, signal) if extension is None else extension
    mech = mechanical_state(geometry, p, abar, extension, signal)
    side = np.tanh(geometry[5] / .001)
    dc, da, dg = p[[DC, DA, DG]] / p[WIDTH]**2
    weighted_mean = dc*cbar + da*abar + dg*mbar

    def profiles(y):
        return y[0], y[2], (weighted_mean - dc*y[0] - da*y[2]) / dg

    def equation(x, y, rates):
        c, a, g = profiles(y)
        rc, ra, _ = reactions(c, a, g, signal, mech[5], x, p, side)
        return np.array((y[1], (rates[0]-rc)/dc, y[3], (rates[1]-ra)/da, c, a))

    def boundary(left, right, rates):
        return np.array((left[1], left[3], right[1], right[3], left[4], left[5],
                         right[4]-cbar, right[5]-abar))

    def jacobian(x, y, rates):
        delta = 2e-6
        state_jac = np.stack([(equation(x, y+v[:, None], rates) - equation(x, y-v[:, None], rates))
                              / (2*delta) for v in delta*np.eye(6)], axis=1)
        rates_jac = np.zeros((6, 2, len(x)))
        rates_jac[1, 0] = 1/dc
        rates_jac[3, 1] = 1/da
        return state_jac, rates_jac

    x = np.linspace(0, 1, 27)
    y = np.array((np.full_like(x, cbar), np.zeros_like(x), np.full_like(x, abar),
                  np.zeros_like(x), cbar*x, abar*x))
    rates = np.asarray(reactions(cbar, abar, mbar, signal, mech[5], .5, p, side)[:2])
    if seed is not None:
        y = seed.sol(x)
        delta_c, delta_a = np.asarray([cbar,abar])-seed.sol(1.)[[4,5]]
        y[0] += delta_c
        y[2] += delta_a
        y[4] += delta_c*x
        y[5] += delta_a*x
        rates = seed.p.copy()
    sol = solve_bvp(equation, boundary, x, y, p=rates, fun_jac=jacobian, tol=tol, max_nodes=900)
    if not sol.success:
        # The two deterministic adjusted starting profiles address Newton failures
        # near sharply peaked spatial states and leave accepted constraints exact.
        for sign in (1., -1.):
            z = y.copy()
            amplitude = sign * .12 * abar
            z[2] += amplitude * np.cos(np.pi*x)
            z[3] -= amplitude * np.pi*np.sin(np.pi*x)
            z[5] += amplitude * np.sin(np.pi*x)/np.pi
            sol = solve_bvp(equation, boundary, x, z, p=rates, fun_jac=jacobian, tol=tol, max_nodes=900)
            if sol.success:
                break
    if not sol.success:
        raise RuntimeError(f"{sol.message}; kappa={geometry[0]:g}, c={cbar:g}, a={abar:g}, S2={signal:g}")
    xi = np.linspace(0, 1, 151)
    density = np.asarray(profiles(sol.sol(xi)))
    integral_c, integral_a = sol.sol(1.)[[4, 5]]
    integral_g = (weighted_mean-dc*integral_c-da*integral_a)/dg
    sol.mass_residual = abs(integral_c+integral_a+integral_g-1)
    sol.boundary_residual = float(np.max(np.abs(boundary(sol.y[:, 0], sol.y[:, -1], sol.p))))
    return sol.p, density, mech, sol


def normalized_means(state):
    y = np.r_[state[:2], 0.]
    e = np.exp(y-y.max())
    return e[:2]/e.sum()


def logit_means(c, a):
    return np.log(np.array((c, a)) / (1-c-a))


def finite_jac(function, at, step=2e-5):
    return np.column_stack([(function(at+d) - function(at-d))/(2*step)
                            for d in step*np.eye(len(at))])


class Equilibria:
    """Equilibria of the BVP-coupled means and two-stage signal."""
    def __init__(self, shell, parameters, maximum_curvature=.060):
        self.p = parameters.packed()
        self.parameters = parameters
        self.maximum_curvature = maximum_curvature
        self.rate_scale = float(parameters.tau_A_min)
        self._root_cache = {}

        @lru_cache(maxsize=512)
        def geometry(kappa):
            return circle("continuation", kappa, shell, parameters).data[0]

        self.geometry = geometry

    def unpack(self, z):
        c, a = normalized_means(z)
        return c, a, z[2], z[3]*KAPPA_SCALE

    def evaluate(self, z, tol=BVP_TOL):
        c, a, s2, k = self.unpack(z)
        geo = self.geometry(float(k))
        return solve_profile(c, a, geo, self.p, s2, tol=tol)

    def equation(self, z):
        # Extend the residual continuously outside the physical box to guide
        # Newton trial steps back. Only unclipped solutions are accepted.
        limited = np.clip(z, [-9., -9., -.01, 0.], [5., 5., 1.01, 0.99*2/self.parameters.chord_um/KAPPA_SCALE])
        rates, _, mech, _ = self.evaluate(limited)
        return np.r_[self.rate_scale*rates, mech[2]-limited[2]] + 3*(limited[:3]-np.asarray(z)[:3]) \
            - 3*(z[3]-limited[3])*np.array((0., 0., 1.))

    def valid(self, z):
        c, a, s2, k = self.unpack(z)
        if not all(np.isfinite(z)) or k < -1e-10 or k > self.maximum_curvature + .001 or not -1e-9 <= s2 <= 1+1e-9:
            return False
        if min(c, a, 1-c-a) < 1e-5:
            return False
        rates, density, mech, _ = self.evaluate(z)
        return bool(density.min() > 0 and max(np.linalg.norm(rates, np.inf), abs(mech[2]-s2)) < ROOT_TOL)

    def roots_at(self, kappa, seeds=()):
        if not seeds and kappa in self._root_cache:
            return self._root_cache[kappa]
        geo = self.geometry(float(kappa))
        prescribed = []

        def uniform(a, s2):
            ext = steady_extension(geo, self.p, a, s2)
            mech = mechanical_state(geo,self.p,a,ext,s2)
            contact = mech[5]
            side = np.tanh(geo[5]/.001)
            dc0 = reactions(0.,a,1-a,s2,contact,.5,self.p,side)[0]
            dc1 = reactions(1.,a,-a,s2,contact,.5,self.p,side)[0]
            c = dc0/(dc0-dc1)
            rate = reactions(c,a,1-c-a,s2,contact,.5,self.p,side)[1]
            return c, np.asarray([self.rate_scale*rate,mech[2]-s2])

        # A well-mixed solve supplies nearby guesses only. Every accepted root
        # below still uses the full spatial BVP, with extra nonuniform seeds.
        for startup in ((.025,.03),(.08,.12),(.18,.32),(.30,.5),(.53,.62),(.74,.80),(.84,.95)):
            with np.errstate(all="ignore"):
                candidate = root(lambda z: uniform(*z)[1],startup,tol=1e-9)
                a,s2 = candidate.x
                c, eq = uniform(a,s2)
            if min(a,c,1-a-c)>0 and -1e-9<=s2<=1+1e-9 and np.linalg.norm(eq,np.inf)<ROOT_TOL:
                trial = np.r_[logit_means(c,a),s2]
                if not any(np.linalg.norm(trial-other)<1e-5 for other in prescribed):
                    prescribed.append(trial)
        prescribed += [np.r_[logit_means(c,a),s2] for c,a,s2 in
                       ((.43,.035,.04),(.34,.13,.28),(.20,.34,.53),(.10,.64,.76),(.04,.82,.93))]
        found = []
        k = kappa/KAPPA_SCALE
        for trial in list(seeds) + prescribed:
            def residual(z):
                return self.equation(np.r_[z,k])

            try:
                sol = root(residual, trial, tol=1e-9, options={"maxfev":80})
                z = np.r_[sol.x, k]
                if any(np.linalg.norm(z-q) < 5e-5 for q in found):
                    continue
                if np.linalg.norm(residual(sol.x), np.inf) < ROOT_TOL and self.valid(z):
                    found.append(z)
            except (RuntimeError, ValueError, FloatingPointError, OverflowError):
                continue
        found.sort(key=lambda z: normalized_means(z)[1])
        if not seeds:
            self._root_cache[kappa] = found
        return found

    def linearization(self, z):
        c, a, s2, k = self.unpack(z)
        geo = self.geometry(float(k))
        ext = steady_extension(geo, self.p, a, s2)
        values = np.array((c,a,ext,s2,s2))
        t1, t2 = self.parameters.tau1_min, self.parameters.tau2_min
        _, _, _, initial_profile = self.evaluate(z)

        @lru_cache(maxsize=18)
        def mean_flow(cm,am,s2):
            # In the shared dynamics contact depends on the fixed geometry.
            # A pure perturbation of the mechanical gap does not alter the
            # instantaneous chemical rate at specified c, a and S2.
            return solve_profile(cm,am,geo,self.p,s2,seed=initial_profile)[0]

        def flow(state):
            cm, am, gap, s1, s2 = state
            rates = mean_flow(cm,am,s2)
            ms = mechanical_state(geo,self.p,am,gap,s2)
            return np.r_[rates, ms[0]-ms[1], (ms[2]-s1)/t1, (s1-s2)/t2]

        for step in (2e-5, 6e-6, 2e-6):
            try:
                return finite_jac(flow,values,step)
            except RuntimeError:
                continue
        raise RuntimeError("Constrained BVP response could not be locally linearized")

    def trace(self, start, forward=1, max_points=260):
        """Follow the actual zero set through a vertical tangent in curvature."""
        q = np.asarray(start, dtype=float)
        points = [q]
        jac = finite_jac(self.equation, q)
        if q[3] <= 2e-5:
            # At the straight geometry use the physical one-sided tangent.
            # The artificial Newton guard on negative curvature has no derivative
            # in the forward branch and must not influence its predictor.
            forward_delta = np.array([0.,0.,0.,2e-5])
            jac[:,3] = (self.equation(q+forward_delta)-self.equation(q))/2e-5
        _, _, v = np.linalg.svd(jac)
        tangent = v[-1]
        if tangent[-1] * forward < 0:
            tangent *= -1
        ds = .035
        for _ in range(max_points):
            predictor = points[-1] + ds*tangent
            if not -1e-9 <= predictor[-1]*KAPPA_SCALE <= self.maximum_curvature+.001:
                break

            def augmented(state):
                return np.r_[self.equation(state), (state-predictor) @ tangent]

            try:
                answer = root(augmented, predictor, tol=3e-9, options={"maxfev":45})
                accept = (np.linalg.norm(augmented(answer.x), np.inf) < ROOT_TOL
                          and np.linalg.norm(answer.x-predictor) < .7*ds and self.valid(answer.x))
            except (RuntimeError, ValueError, FloatingPointError, OverflowError):
                accept = False
            if not accept:
                ds *= .5
                if ds < .001:
                    break
                continue
            prev = points[-1]
            points.append(answer.x)
            tangent = (answer.x-prev) / np.linalg.norm(answer.x-prev)
            if np.linalg.norm(answer.x-predictor) > .25*ds:
                ds = max(.004, .75*ds)
            else:
                ds = min(.075, 1.13*ds)
        return np.asarray(points)

    def refine_fold(self, z):
        def equation(state):
            jac = finite_jac(self.equation, state)[:, :3]
            singular = np.linalg.svd(jac, compute_uv=False)
            # Signed determinant scaled by the two transverse singular values.
            return np.r_[self.equation(state), np.linalg.det(jac)/max(singular[0]*singular[1], 1e-12)]

        sol = root(equation, z, tol=2e-7, options={"maxfev":80})
        residual = np.linalg.norm(equation(sol.x), np.inf)
        if residual > 3e-6 or not self.valid(sol.x):
            return None
        return sol.x


def bending_measure(frame):
    if len(frame) < 4:
        return np.nan, len(frame)
    line = frame[["c", "a"]].to_numpy(float)
    centred = line-line.mean(axis=0)
    sv = np.linalg.svd(centred, compute_uv=False)
    return float(sv[-1]/np.sqrt(len(line))), len(line)


def compute_rate_planes(problem, fixed, mesh_side):
    flow_rows, curve_rows, diagnostics, unresolved = [], [], [], []
    for geometry, k in fixed:
        rows = []
        curve = []
        g = problem.geometry(k)
        roots = problem.roots_at(k)
        if not roots:
            raise RuntimeError(f"No physical BVP equilibrium found for the {geometry} reference")
        reference_s = roots[-1][2]

        @lru_cache(maxsize=64)
        def local_s(a):
            s = signal_roots(g, problem.p, a)
            if not s:
                raise RuntimeError(f"No steady signal closure at {geometry}, a={a}")
            return min(s, key=lambda x: abs(x-reference_s)), len(s)

        @lru_cache(maxsize=2048)
        def point(c, a):
            s2, sheet_count = local_s(a)
            rates, den, mech, sol = solve_profile(c,a,g,problem.p,s2)
            return rates, den, mech, sol, sheet_count, s2

        for a in np.linspace(.02, .80, mesh_side):
            a_rows = []
            for c in np.linspace(.02, .80, mesh_side):
                if c+a >= .97:
                    continue
                try:
                    rates, den, _, sol, sheets, s2 = point(float(c),float(a))
                    a_rows.append(dict(geometry=geometry, curvature=k, c=c, a=a, dc=rates[0], da=rates[1],
                        signal=s2, minimum_density=den.min(), min_density=den.min(), admissible=den.min()>0,
                        max_rms_residual=sol.rms_residuals.max(), mass_residual=sol.mass_residual,
                        boundary_residual=sol.boundary_residual, signal_sheets=sheets, converged=True))
                except RuntimeError:
                    a_rows.append(dict(geometry=geometry, curvature=k, c=c, a=a, admissible=False, converged=False))
            rows.extend(a_rows)

        # Follow dc roots at fixed a and da roots at fixed c. Using complementary
        # scan orientations resolves the axial nullcline even along segments
        # nearly parallel to the c axis. A missing trace splits the component.
        for kind, j in (("dc",0), ("da",1)):
            previous = []
            next_component = 0
            frame = pd.DataFrame(rows)
            held, variable = ("a","c") if kind=="dc" else ("c","a")
            for hold, data in frame.groupby(held, sort=True):
                data = data.sort_values(variable)
                candidates = []
                refined = {}
                for left, right in zip(data.iloc[:-1].itertuples(), data.iloc[1:].itertuples()):
                    if not (left.converged and right.converged):
                        continue
                    gl, gr = getattr(left,kind), getattr(right,kind)
                    if gl*gr > 0:
                        continue
                    low, high = getattr(left,variable), getattr(right,variable)
                    seed1, seed2 = point(float(left.c),float(left.a))[3], point(float(right.c),float(right.a))[3]

                    def supported(q):
                        c,a = (q,hold) if kind=="dc" else (hold,q)
                        try:
                            return point(float(c),float(a))
                        except RuntimeError as err:
                            guesses = (seed1,seed2) if q-low < high-q else (seed2,seed1)
                            s2, sheets = local_s(float(a))
                            for seed in guesses:
                                try:
                                    rates, den, ms, sol = solve_profile(c,a,g,problem.p,s2,seed=seed)
                                    return rates, den, ms, sol, sheets, s2
                                except RuntimeError:
                                    continue
                            raise err

                    try:
                        rr = brentq(lambda q: supported(q)[0][j],low,high,xtol=2e-10)
                        refined[rr] = supported(rr)
                    except (RuntimeError,ValueError) as err:
                        unresolved.append(dict(geometry=geometry,rate=kind,fixed_coordinate=held,fixed_value=hold,
                                               search_coordinate=variable,search_low=low,search_high=high,
                                               reason=f"BVP root bracket could not be continued: {err}"))
                        continue
                    if abs(refined[rr][0][j]) > 1e-7:
                        unresolved.append(dict(geometry=geometry,rate=kind,fixed_coordinate=held,fixed_value=hold,
                                               search_coordinate=variable,search_low=low,search_high=high,
                                               reason="Sign bracket ends lay on different spatial profiles"))
                        continue
                    if not any(abs(rr-val)<1e-7 for val in candidates):
                        candidates.append(rr)
                present = []
                used = set()
                for rr in candidates:
                    nearby = sorted((abs(rr-old), number) for old, number in previous if number not in used)
                    if nearby and nearby[0][0] < .19:
                        number = nearby[0][1]
                    else:
                        number = next_component
                        next_component += 1
                    used.add(number)
                    _, den, _, _, shots, s2 = refined[rr]
                    if den.min() > 0:
                        present.append((rr,number))
                        c,a = (rr,hold) if kind=="dc" else (hold,rr)
                        curve.append(dict(geometry=geometry,curvature=k,signal=s2,name=kind,component=number,c=c,a=a,
                                          admissible=True,signal_sheets=shots))
                previous = present
        table = pd.DataFrame(curve,columns=["geometry","curvature","signal","name","component","c","a",
                                             "admissible","signal_sheets"])
        for kind in ("dc","da"):
            points = table.loc[table.name==kind]
            for component, group in points.groupby("component"):
                width, n = bending_measure(group)
                diagnostics.append(dict(geometry=geometry, name=kind, component=int(component),
                    orthogonal_line_rms=float(width) if np.isfinite(width) else None, points=n))
        flow_rows.extend(rows)
        curve_rows.extend(curve)
    return flow_rows, curve_rows, diagnostics, unresolved


def same_branch(candidate, branches, cap=.11):
    for branch in branches:
        if np.linalg.norm(branch-candidate, axis=1).min() < cap:
            return True
    return False


def compute_branches(problem):
    anchors = np.unique(np.r_[np.linspace(0, problem.maximum_curvature, 13), .010, .020])
    branches, multistart, failures = [], [], []
    for k in anchors:
        roots = problem.roots_at(float(k))
        multistart.append({"curvature":float(k), "number_of_positive_roots":len(roots)})
        for z in roots:
            if same_branch(z,branches):
                continue
            back = problem.trace(z,-1)
            forward = problem.trace(z,1)
            path = np.r_[back[:0:-1], forward]
            if len(path) > 1:
                branches.append(path)
            else:
                failures.append({"curvature":float(k),"point":z.tolist()})
    if not branches:
        raise RuntimeError("Pseudo-arclength corrector did not find a physical branch")
    return branches, multistart, failures


def write_plane_tables(problem, fixed, mesh_side):
    rate_rows, null_rows, curve_qa, unresolved = compute_rate_planes(problem,fixed,mesh_side)
    flow, nulls = pd.DataFrame(rate_rows), pd.DataFrame(null_rows)
    flow.to_csv(HERE/"bvp_rate_plane.csv", index=False)
    nulls.to_csv(HERE/"bvp_nullclines.csv", index=False)
    pd.DataFrame(unresolved,columns=["geometry","rate","fixed_coordinate","fixed_value","search_coordinate",
                                     "search_low","search_high","reason"]).to_csv(
        HERE/"bvp_unresolved_nullcline_intervals.csv",index=False)
    return flow, curve_qa, unresolved


def phase_planes(shell, p, mesh_side=23, parameter_source=None, branch_only=False):
    """Produce both the local rate-plane atlas and continued equilibria."""
    problem = Equilibria(shell,p)
    fixed = [("Straight",0.),("R100",.01),("R50",.02),("high_kappa",.05)]
    if branch_only:
        flow = pd.read_csv(HERE/"bvp_rate_plane.csv")
        nulls = pd.read_csv(HERE/"bvp_nullclines.csv")
        unresolved = pd.read_csv(HERE/"bvp_unresolved_nullcline_intervals.csv")
        curve_qa = []
        for (geometry,kind,k), group in nulls.groupby(["geometry","name","component"]):
            width,n = bending_measure(group)
            curve_qa.append(dict(geometry=geometry,name=kind,component=int(k), points=n,
                                 orthogonal_line_rms=float(width) if np.isfinite(width) else None))
    else:
        flow, curve_qa, unresolved = write_plane_tables(problem,fixed,mesh_side)
    print(f"phase atlas: {len(flow)} BVP trial points; tracing equilibrium branches",flush=True)
    components, multistart, failures = compute_branches(problem)
    rows, folds, intervals, profiles = [], [], [], []
    stability_failures = []
    for branch, path in enumerate(components):
        k = path[:,3]*KAPPA_SCALE
        corrected = []
        for j in range(1,len(k)-1):
            if (k[j]-k[j-1])*(k[j+1]-k[j]) >= 0:
                continue
            bracket = sorted([float(k[j-1]),float(k[j]),float(k[j+1])])
            try:
                det_zero = problem.refine_fold(path[j])
            except (RuntimeError,ValueError,FloatingPointError,OverflowError):
                det_zero = None
            if det_zero is None:
                intervals.append(dict(kind="unrefined_turning_candidate",kappa_low=bracket[0],kappa_high=bracket[-1],
                                      detail=f"branch {branch}: curvature tangent changes sign; determinant refinement did not pass"))
                continue
            try:
                eig = np.linalg.eigvals(problem.linearization(det_zero))
            except RuntimeError as err:
                intervals.append(dict(kind="unresolved_fold_stability",kappa_low=bracket[0],kappa_high=bracket[-1],
                                      detail=f"branch {branch}: {err}"))
                continue
            close = eig[np.argmin(np.abs(eig))]
            equilibrium_jac = finite_jac(problem.equation,det_zero)
            left, singular, right = np.linalg.svd(equilibrium_jac[:,:3])
            transversality = abs(left[:,-1] @ equilibrium_jac[:,3])
            ds = 2e-4
            direction = np.r_[right[-1],0.]
            acceleration = (problem.equation(det_zero+ds*direction)-2*problem.equation(det_zero)
                            +problem.equation(det_zero-ds*direction))/ds**2
            quadratic = abs(left[:,-1] @ acceleration)
            if (abs(close)>5e-5 or transversality<=1e-5 or quadratic<=1e-4 or singular[-2]<=1e-4
                    or any(np.linalg.norm(x-det_zero)<3e-4 for x in corrected)):
                continue
            corrected.append(det_zero)
            c,a,s2,k0 = problem.unpack(det_zero)
            if any(abs(fold["curvature"]-k0)<2e-7 and abs(fold["a"]-a)<1e-4 for fold in folds):
                continue
            rates, den, ms, _ = problem.evaluate(det_zero)
            fold_row = dict(branch=branch,arc_index=j,curvature=k0,theta=problem.geometry(k0)[1],c=c,a=a,
                signal=s2,s1=s2,s2=s2,tension_nN_um=ms[3],eigenvalue_abs=float(abs(close)),
                real_eigenvalue=float(np.real(close)),min_density=den.min(),
                transversality_abs=transversality,quadratic_coefficient_abs=quadratic,
                other_state_singular_value=singular[-2],
                bvp_and_gate_residual=max(np.linalg.norm(rates,np.inf),abs(ms[2]-s2)))
            folds.append(fold_row)
            intervals.append(dict(kind="saddle_node_fold",kappa_low=min(bracket[0],k0),kappa_high=max(bracket[-1],k0),
                                  detail=f"branch {branch}: tangency fixed at {k0:.7f} um^-1, |lambda_0|={abs(close):.3g} min^-1"))
        previous = None
        arc = 0.
        for j,z in enumerate(path):
            if j:
                arc += np.linalg.norm(z-path[j-1])
            c,a,s2,k0 = problem.unpack(z)
            rates, den, ms, sol = problem.evaluate(z)
            try:
                eig = np.linalg.eigvals(problem.linearization(z))
                stability = np.real(eig).max()
            except RuntimeError as err:
                stability = np.nan
                stability_failures.append(dict(branch=branch,arc_index=j,curvature=k0,reason=str(err)))
            if previous is not None and (previous["tension_nN_um"]-p.tension_critical)*(ms[3]-p.tension_critical) < 0:
                bracket = sorted((previous["curvature"],k0))
                intervals.append(dict(kind="load_gate_crossing",kappa_low=bracket[0],kappa_high=bracket[1],
                    detail=f"branch {branch}: N_out crosses N_c"))
            previous = dict(branch=branch,arc_index=j,arclength=arc,curvature=k0,theta=problem.geometry(k0)[1],
                c=c,a=a,signal=s2,s1=s2,s2=s2,tension_nN_um=ms[3],threshold=p.tension_critical,speed_um_h=ms[1]*60,
                residual=max(np.linalg.norm(rates,np.inf),abs(ms[2]-s2)),minimum_density=den.min(),
                max_real_eigenvalue=stability,stable=bool(stability < -1e-5),stability_resolved=bool(np.isfinite(stability)),
                admissible=bool(den.min()>0),
                spatial_bvp_residual=sol.rms_residuals.max(),mass_residual=sol.mass_residual,
                boundary_residual=sol.boundary_residual,fold_marker=any(np.linalg.norm(x-z)<.041 for x in corrected))
            rows.append(previous)
        # Quantify the smooth switch by its 10–90% signal span on this component.
        signal = path[:,2]
        lo, hi = np.min(signal), np.max(signal)
        if hi-lo>.1:
            frac = (signal-lo)/(hi-lo)
            transition = np.flatnonzero((frac >= .1) & (frac <= .9))
            if len(transition):
                idx = np.arange(max(0,transition.min()-1),min(len(k),transition.max()+2))
                limits = [float(np.min(k[idx])),float(np.max(k[idx]))]
                intervals.append(dict(kind="response_10_90_bracket",kappa_low=limits[0],kappa_high=limits[1],
                    detail=f"branch {branch}: brackets of signal 10–90% traversal across sampled continuation"))
    for name,k in fixed:
        for j,z in enumerate(problem.roots_at(k)):
            _, den, _, _ = problem.evaluate(z)
            for x, y in zip(np.linspace(0,1,den.shape[1]),den.T):
                profiles.append(dict(geometry=name,curvature=k,branch=j,xi=x,cortex=y[0],axial=y[1],monomer=y[2]))
    HERE.mkdir(parents=True, exist_ok=True)
    continuation = pd.DataFrame(rows)
    continuation.to_csv(HERE/"gate_continuation.csv",index=False)
    columns = ["branch","arc_index","curvature","theta","c","a","signal","s1","s2","tension_nN_um",
               "eigenvalue_abs","real_eigenvalue","min_density","bvp_and_gate_residual","transversality_abs",
               "quadratic_coefficient_abs","other_state_singular_value"]
    pd.DataFrame(folds,columns=columns).to_csv(HERE/"bvp_folds.csv",index=False)
    pd.DataFrame(intervals,columns=["kind","kappa_low","kappa_high","detail"]).to_csv(
        HERE/"bvp_transition_intervals.csv",index=False)
    pd.DataFrame(profiles).to_csv(HERE/"bvp_spatial_profiles.csv",index=False)
    pd.DataFrame(multistart).to_csv(HERE/"bvp_multistart_scan.csv",index=False)
    info = dict(parameters=asdict(p), flow_points=len(flow), branch_points=len(continuation),
        failed_trial_grid_points=int((~flow.converged).sum()), inadmissible_grid_points=int((~flow.admissible).sum()),
        max_bvp_residual=float(max(flow.max_rms_residual.max(),continuation.spatial_bvp_residual.max())),
        max_bvp_mass_error=float(max(flow.mass_residual.max(),continuation.mass_residual.max())),
        max_boundary_error=float(max(flow.boundary_residual.max(),continuation.boundary_residual.max())),
        min_bvp_admissible_density=float(flow.loc[flow.admissible,"min_density"].min()),
        equilibrium_min_density=float(continuation.minimum_density.min()),
        max_equilibrium_residual=float(continuation.residual.max()), detected_component_count=len(components),
        confirmed_folds=len(folds), maximum_fixed_curvature_root_count=max(x["number_of_positive_roots"] for x in multistart),
        detected_stable_points=int(continuation.stable.sum()),
        detected_unstable_points=int(((~continuation.stable)&continuation.stability_resolved).sum()),
        unresolved_stability_points=stability_failures,
        failed_seeds=failures, transition_intervals=intervals, nullcline_line_residuals=curve_qa,
        unresolved_nullcline_brackets=len(unresolved),
        stability_method="5x5 linearization of projected c,a,relative extension,S1,S2 flow, with no translation or total mass modes")
    if parameter_source is not None:
        path = Path(parameter_source).resolve()
        info["parameter_source"] = str(path)
        info["parameter_source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (HERE/"bvp_verification.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return info


if __name__ == "__main__":
    import argparse
    from .geometry import load_shell
    from .unified_model import Parameters

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, default=DATA_DIR/"calibration.json")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--mesh-side", type=int, default=23)
    parser.add_argument("--plane-only", action="store_true", help="Recompute the rate and nullcline tables only")
    parser.add_argument("--branch-only", action="store_true", help="Retain existing rate and nullcline tables")
    parser.add_argument("--transition-plane", action="store_true", help="Write the standalone switch slice at 0.015 um^-1")
    args = parser.parse_args()
    HERE = args.output_dir.resolve()
    HERE.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.parameters.read_text(encoding="utf8"))
    parameters = Parameters(**data.get("parameters", data))
    if args.transition_plane:
        problem = Equilibria(load_shell(),parameters)
        flow, lines, qa, unresolved = compute_rate_planes(problem,[("switch_k015",.015)],args.mesh_side)
        pd.DataFrame(flow).to_csv(HERE/"bvp_transition_rate_plane.csv",index=False)
        pd.DataFrame(lines).to_csv(HERE/"bvp_transition_nullclines.csv",index=False)
        roots = []
        for z in problem.roots_at(.015):
            c,a,s2,k = problem.unpack(z)
            rates,density,ms,_ = problem.evaluate(z)
            eig = np.linalg.eigvals(problem.linearization(z))
            roots.append(dict(curvature=k,c=c,a=a,s1=s2,s2=s2,min_density=float(density.min()),
                max_equilibrium_residual=float(max(np.linalg.norm(rates,np.inf),abs(ms[2]-s2))),
                max_real_eigenvalue=float(np.real(eig).max())))
        result = dict(roots=roots, curve_diagnostics=qa, unresolved_brackets=unresolved)
        record = HERE/"bvp_transition_slice_verification.json"
        record.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    elif args.plane_only:
        fixed = [("Straight",0.),("R100",.01),("R50",.02),("high_kappa",.05)]
        result = write_plane_tables(Equilibria(load_shell(),parameters),fixed,args.mesh_side)
        receipt = HERE/"bvp_verification.json"
        if receipt.exists():
            current = json.loads(receipt.read_text(encoding="utf8"))
            if current.get("parameters") != asdict(parameters):
                raise ValueError("Plane calibration differs from the saved continuation")
            current["nullcline_line_residuals"] = result[1]
            current["unresolved_nullcline_brackets"] = len(result[2])
            receipt.write_text(json.dumps(current,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        print(f"Phase plane: {len(result[0])} trials, {len(result[2])} unresolved brackets",flush=True)
    else:
        print(json.dumps(phase_planes(load_shell(),parameters,args.mesh_side,args.parameters,args.branch_only),
                         indent=2),flush=True)
