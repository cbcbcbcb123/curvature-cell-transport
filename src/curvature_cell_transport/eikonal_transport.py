"""2D Eikonal tissue-network transport, H3 homogenization, and Frozen-WT counterfactual bypass solver."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict

from numba import njit
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from skimage.morphology import skeletonize

from .geometry import DATA_DIR, circle, load_shell
from .unified_model import observables, simulate

TARGET_SPACING = 0.8
CROP_SIDE_UM = 250.0
SPEED_FLOOR = 0.2
NUCLEUS_WIDTH_TRANSITION_UM = 1.5
DEFAULT_NUC_WIDTH_UM = 8.31839541
SCENARIOS = {
    "soft": {"B": 0.5, "G": 1.0},
    "wt": {"B": 1.0, "G": 1.0},
    "block": {"B": 1.0, "G": 0.35},
}
DIRECTIONS = ("LR", "TB")


def load_reference_speed_lut(path: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load the precomputed W_model = 10 um quasi-steady circular speed lookup table."""
    lut_path = DATA_DIR / "eikonal_speed_lut_W10.csv" if path is None else Path(path)
    df = pd.read_csv(lut_path, float_precision="round_trip")
    return {col: df[col].to_numpy(dtype=np.float64) for col in df.columns}


def build_speed_lut(
    parameters=None,
    shell=None,
    scenarios: dict[str, dict[str, float]] | None = None,
    kappa_grid: np.ndarray | None = None,
    circle_horizon_min: float = 960.0,
) -> dict[str, np.ndarray]:
    """Compute quasi-steady circular speed lookup tables from the full spatial PDE solver."""
    from . import load_calibration

    if parameters is None:
        parameters, _ = load_calibration()
    if shell is None:
        shell = load_shell()
    if scenarios is None:
        scenarios = SCENARIOS
    kappa = np.linspace(0.0, 0.064, 33) if kappa_grid is None else np.asarray(kappa_grid, dtype=float)
    lut: dict[str, np.ndarray] = {"kappa_um_inv": kappa}
    for scenario, kwargs in scenarios.items():
        p = replace(parameters, **kwargs)
        speeds = []
        for k in kappa:
            profile = circle(f"{scenario}_{k:.4f}", float(k), shell, p)
            result = simulate(profile, p, initial_signal=0.0, circle_horizon_min=circle_horizon_min)
            speed, err, _ = observables(profile, p, result)
            if err >= 1e-9 or speed <= 0.0:
                raise RuntimeError(f"Speed lookup failure: {scenario}, k={k}, mass_err={err}, speed={speed}")
            speeds.append(float(speed * 60.0))
        lut[f"v_{scenario}_um_h"] = np.asarray(speeds, dtype=np.float64)
    return lut


def finite_nucleus_curvature(pore, pixel_um, L_n_um):
    """Replicate Fig. 5e branch operations and speed up label lookup by bounding boxes."""
    skel = skeletonize(pore)
    neighbours = np.ones((3, 3), dtype=np.int32)
    neighbours[1, 1] = 0
    degree = ndimage.convolve(skel.astype(np.int32), neighbours, mode="constant") * skel
    labels, _ = ndimage.label(skel & (degree <= 2), structure=np.ones((3, 3), dtype=int))
    kappa = np.full(skel.shape, np.nan)
    sigma = 2.5 / pixel_um
    for label, region in enumerate(ndimage.find_objects(labels), 1):
        if region is None:
            continue
        relative_y, relative_x = np.nonzero(labels[region] == label)
        if len(relative_y) < 8:
            continue
        ys = relative_y + region[0].start
        xs = relative_x + region[1].start
        points = list(zip(ys.tolist(), xs.tolist()))
        point_set = set(points)
        adjacency = {
            (r, c): [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                     if (dr or dc) and (r + dr, c + dc) in point_set]
            for r, c in points
        }
        ends = [point for point, edges in adjacency.items() if len(edges) == 1]
        current = ends[0] if ends else points[0]
        path = [current]
        seen = {current}
        while True:
            next_point = next((point for point in adjacency[current] if point not in seen), None)
            if next_point is None:
                break
            current = next_point
            path.append(current)
            seen.add(current)
        if len(path) < 8:
            continue
        ys, xs = np.asarray(path).T
        py = ndimage.gaussian_filter1d(ys.astype(float) * pixel_um, sigma=sigma, mode="nearest")
        px = ndimage.gaussian_filter1d(xs.astype(float) * pixel_um, sigma=sigma, mode="nearest")
        dx, dy = np.gradient(px), np.gradient(py)
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        rate = np.abs(dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)
        win = max(3, int(round(L_n_um / max(float(np.mean(np.hypot(dx, dy))), 1e-6))))
        values = ndimage.uniform_filter1d(rate, size=min(win, len(rate)), mode="nearest")
        kappa[ys, xs] = np.maximum(0., values)
    valid = np.isfinite(kappa)
    count = int(valid.sum())
    if count == 0:
        return None, 0
    iy, ix = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return kappa[iy, ix], count

def connectivity(pore, step, diagonal_mode="OR"):
    h, w = pore.shape
    yy, xx = np.nonzero(pore)
    pid = np.full(pore.shape, -1, dtype=np.int32)
    pid[yy, xx] = np.arange(len(yy), dtype=np.int32)
    starts, ends, lengths = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = slice(0, h - dy), slice(dy, h)
        c0, c1 = slice(max(0, -dx), w - max(0, dx)), slice(max(0, dx), w - max(0, -dx))
        u, v = pid[r0, c0], pid[r1, c1]
        valid = (u >= 0) & (v >= 0)
        if dy and dx:
            if diagonal_mode.upper() == "OR":
                valid &= (pid[r0, c1] >= 0) | (pid[r1, c0] >= 0)
            elif diagonal_mode.upper() == "AND":
                valid &= (pid[r0, c1] >= 0) & (pid[r1, c0] >= 0)
            else:
                raise ValueError(f"Unsupported diagonal_mode: {diagonal_mode}")
        starts.append(u[valid])
        ends.append(v[valid])
        lengths.append(np.full(int(valid.sum()), np.hypot(dy, dx) * step))
    u, v, lengths = np.concatenate(starts), np.concatenate(ends), np.concatenate(lengths)
    return pid, yy, xx, np.r_[u, v], np.r_[v, u], np.tile(lengths, 2)

def arrival(n, u, v, cost, sources, boundary_cost, terminal, exit_cost, predecessors=False):
    """Apply costs from the true entry face with a directed virtual super-source."""
    if not len(sources):
        return np.zeros(n, dtype=bool), np.full(len(terminal), np.nan), None
    source_links = np.full(len(sources), n, dtype=np.int32)
    graph = csr_matrix((np.r_[cost, boundary_cost],
                        (np.r_[u, source_links], np.r_[v, sources])),
                       shape=(n + 1, n + 1))
    result = dijkstra(graph, directed=True, indices=n, return_predecessors=predecessors)
    distance, pred = result if predecessors else (result, None)
    reached = np.isfinite(distance[:n])
    node_times = np.where(reached, distance[:n], np.nan)
    terminal_times = node_times[terminal] + exit_cost
    if np.isinf(node_times).any() or np.isinf(terminal_times).any():
        raise AssertionError("Infinity leaked into published arrival values.")
    return reached, terminal_times, pred

@njit(cache=False)
def retrace(pred, targets, yy, xx, step, src_length, dst_length,
            speeds, floor):
    """Integrate physical lengths and edge slowness along all winning paths."""
    n = len(yy)
    lengths = np.full(n + 1, -1.)
    times = np.full(n + 1, -1.)
    first = np.full(n + 1, -1, np.int32)
    lengths[n], times[n], first[n] = 0., 0., n
    stack = np.empty(n + 1, np.int32)
    finish_lengths = np.empty(len(targets))
    finish_times = np.empty(len(targets))
    first_ids = np.empty(len(targets), np.int32)
    for index, target in enumerate(targets):
        at = target
        depth = 0
        while lengths[at] < 0.:
            stack[depth] = at
            depth += 1
            at = pred[at]
            if at < 0 or depth > n:
                raise RuntimeError("Disconnected or cyclic predecessor on a reachable path.")
        for j in range(depth - 1, -1, -1):
            node = stack[j]
            previous = pred[node]
            if previous == n:
                length = src_length
                speed = max(speeds[node], floor)
                first[node] = node
            else:
                delta_y = float(yy[node] - yy[previous])
                delta_x = float(xx[node] - xx[previous])
                length = np.sqrt(delta_y ** 2 + delta_x ** 2) * step
                speed = max(.5 * (speeds[node] + speeds[previous]), floor)
                first[node] = first[previous]
            lengths[node] = lengths[previous] + length
            times[node] = times[previous] + length / speed
        finish_lengths[index] = lengths[target] + dst_length
        finish_times[index] = times[target] + dst_length / max(speeds[target], floor)
        first_ids[index] = first[target]
    return finish_lengths, finish_times, first_ids

@njit(cache=False)
def path_matches(first_tree, second_tree, target, n):
    """Check route equality for each target using cached common predecessor suffixes."""
    same = np.full(n + 1, -1, np.int8)
    same[n] = 1
    stack = np.empty(n + 1, np.int32)
    count_same = 0
    for endpoint in target:
        current = endpoint
        depth = 0
        while same[current] < 0:
            a, b = first_tree[current], second_tree[current]
            if a != b:
                same[current] = 0
                break
            stack[depth] = current
            depth += 1
            current = a
            if current < 0 or depth > n:
                raise RuntimeError("Disconnected common predecessor on a reachable path.")
        for j in range(depth):
            same[stack[j]] = same[current]
        count_same += same[endpoint]
    return count_same

def bounded_tau(distance, fov):
    tau = distance / fov
    if np.any(tau < 1. - 2e-12):
        raise RuntimeError("A connected path is shorter than the distance between crop faces.")
    return np.maximum(tau, 1.)

def summarize_paths(fov, t, length, path_time, tau_geom, full_harm):
    time_rec = length / (length / path_time)
    path_speed = length / path_time
    t_med = float(np.median(t))
    order = np.argsort(t, kind="stable")
    central = order[(len(order) - 1) // 2:len(order) // 2 + 1]
    tau_path = float(np.median(bounded_tau(length, fov)))
    tau_paired = float(bounded_tau(float(np.mean(length[central])), fov))
    v_path_harm = float(np.median(path_speed))
    v_path_harm_paired = float(np.mean(length[central]) / np.mean(path_time[central]))
    v_exact = float(fov / np.median(time_rec))
    v_eff = fov / t_med
    path_error = float(np.max(np.abs(path_time - t)))
    exact_error = abs(v_eff - v_exact)
    if path_error > 2e-9 or exact_error > 2e-9:
        raise RuntimeError(f"Arrival/path-integral mismatch: {path_error}, {exact_error}")
    v_geom_sel = v_path_harm / tau_geom
    v_win_med = v_path_harm / tau_path
    return {
        "T_med_{}_h": t_med, "v_eff_{}_um_h": v_eff, "v_path_harm_{}_um_h": v_path_harm,
        "v_path_harm_paired_{}_um_h": v_path_harm_paired, "eta_sel_{}": v_path_harm / full_harm,
        "eta_sel_paired_{}": v_path_harm_paired / full_harm,
        "tau_path_{}": tau_path, "tau_path_paired_{}": tau_paired,
        "L_path_med_{}_um": float(np.median(length)),
        "v_exact_{}_um_h": v_exact, "v_geom_sel_{}_um_h": v_geom_sel,
        "v_win_med_{}_um_h": v_win_med,
        "log_jensen_{}": float(np.log(v_eff / v_win_med)),
        "log_detour_{}": float(np.log(tau_geom / tau_path)),
        "log_closure_geom_{}": float(np.log(v_eff / v_geom_sel)),
        "path_integral_residual_{}_h": path_error,
        "path_closure_residual_{}_um_h": exact_error,
    }

@njit(cache=False)
def _trace_path_nodes(pred, target: int, super_src: int, buf) -> int:
    """Trace target back to entry node (excluding virtual super_src), return length in forward order."""
    k = 0
    cur = target
    while cur != super_src:
        buf[k] = cur
        k += 1
        cur = pred[cur]
    # reverse in place
    for j in range(k // 2):
        tmp = buf[j]
        buf[j] = buf[k - 1 - j]
        buf[k - 1 - j] = tmp
    return k


@njit(cache=False)
def analyze_exits_numba(
    targets,
    wt_pred,
    bl_pred,
    wt_first,
    bl_first,
    yy,
    xx,
    step: float,
    t_blk_actual,
    t_blk_on_wt,
    len_wt,
    len_blk,
    kappa,
    w_loc,
    r_n_um: float,
    two_rn_um: float,
):
    """Evaluate exact per-exit counterfactual benefit, Hausdorff distance, r_n overlap, and path geometry."""
    n = len(yy)
    super_src = n
    m = len(targets)
    rn2 = r_n_um * r_n_um

    buf_wt = np.empty(n + 1, np.int32)
    buf_bl = np.empty(n + 1, np.int32)

    b_route = np.empty(m, np.float64)
    dt_gain = np.empty(m, np.float64)
    route_changed = np.empty(m, np.uint8)
    entry_changed = np.empty(m, np.uint8)
    d_max_um = np.empty(m, np.float64)
    d_mean_um = np.empty(m, np.float64)
    ov_rn = np.empty(m, np.float64)
    len_ratio = np.empty(m, np.float64)

    wt_kap_mean = np.empty(m, np.float64)
    bl_kap_mean = np.empty(m, np.float64)
    wt_kap_hi_frac = np.empty(m, np.float64)
    bl_kap_hi_frac = np.empty(m, np.float64)
    wt_w_med = np.empty(m, np.float64)
    bl_w_med = np.empty(m, np.float64)
    wt_w_p10 = np.empty(m, np.float64)
    bl_w_p10 = np.empty(m, np.float64)
    wt_narrow_frac = np.empty(m, np.float64)
    bl_narrow_frac = np.empty(m, np.float64)

    for idx in range(m):
        tgt = targets[idx]
        tb = t_blk_actual[idx]
        tw = t_blk_on_wt[idx]
        dt_gain[idx] = tw - tb
        b_route[idx] = 1.0 - tb / tw if tw > 0.0 else 0.0
        len_ratio[idx] = len_blk[idx] / len_wt[idx]
        entry_changed[idx] = 1 if wt_first[idx] != bl_first[idx] else 0

        kw = _trace_path_nodes(wt_pred, tgt, super_src, buf_wt)
        kb = _trace_path_nodes(bl_pred, tgt, super_src, buf_bl)

        same = kw == kb
        if same:
            for a in range(kw):
                if buf_wt[a] != buf_bl[a]:
                    same = False
                    break
        route_changed[idx] = 0 if same else 1

        # Geometry stats along WT path
        sum_kw = 0.0
        hi_kw = 0
        nar_w = 0
        w_vals_wt = np.empty(kw, np.float64)
        for a in range(kw):
            nd = buf_wt[a]
            kv = kappa[nd]
            wv = w_loc[nd]
            sum_kw += kv
            if kv > 0.0175:
                hi_kw += 1
            if wv < two_rn_um:
                nar_w += 1
            w_vals_wt[a] = wv
        wt_kap_mean[idx] = sum_kw / kw
        wt_kap_hi_frac[idx] = hi_kw / kw
        wt_narrow_frac[idx] = nar_w / kw
        w_vals_wt.sort()
        wt_w_med[idx] = w_vals_wt[kw // 2]
        wt_w_p10[idx] = w_vals_wt[int(0.1 * (kw - 1))]

        # Geometry stats along Blocked path
        sum_kb = 0.0
        hi_kb = 0
        nar_b = 0
        w_vals_bl = np.empty(kb, np.float64)
        for b in range(kb):
            nd = buf_bl[b]
            kv = kappa[nd]
            wv = w_loc[nd]
            sum_kb += kv
            if kv > 0.0175:
                hi_kb += 1
            if wv < two_rn_um:
                nar_b += 1
            w_vals_bl[b] = wv
        bl_kap_mean[idx] = sum_kb / kb
        bl_kap_hi_frac[idx] = hi_kb / kb
        bl_narrow_frac[idx] = nar_b / kb
        w_vals_bl.sort()
        bl_w_med[idx] = w_vals_bl[kb // 2]
        bl_w_p10[idx] = w_vals_bl[int(0.1 * (kb - 1))]

        if same:
            d_max_um[idx] = 0.0
            d_mean_um[idx] = 0.0
            ov_rn[idx] = 1.0
            continue

        # Exact min Euclidean distance from each node on A to B and B to A
        min_d2_b = np.empty(kb, np.float64)
        for b in range(kb):
            nb = buf_bl[b]
            yb = float(yy[nb]) * step
            xb = float(xx[nb]) * step
            best = 1e30
            for a in range(kw):
                na = buf_wt[a]
                dy = yb - float(yy[na]) * step
                dx = xb - float(xx[na]) * step
                d2 = dy * dy + dx * dx
                if d2 < best:
                    best = d2
            min_d2_b[b] = best

        min_d2_w = np.empty(kw, np.float64)
        for a in range(kw):
            na = buf_wt[a]
            ya = float(yy[na]) * step
            xa = float(xx[na]) * step
            best = 1e30
            for b in range(kb):
                nb = buf_bl[b]
                dy = ya - float(yy[nb]) * step
                dx = xa - float(xx[nb]) * step
                d2 = dy * dy + dx * dx
                if d2 < best:
                    best = d2
            min_d2_w[a] = best

        h_max = 0.0
        sum_b = 0.0
        in_b = 0
        for b in range(kb):
            d2 = min_d2_b[b]
            if d2 <= rn2:
                in_b += 1
            d = np.sqrt(d2)
            if d > h_max:
                h_max = d
            sum_b += d

        sum_w = 0.0
        in_w = 0
        for a in range(kw):
            d2 = min_d2_w[a]
            if d2 <= rn2:
                in_w += 1
            d = np.sqrt(d2)
            if d > h_max:
                h_max = d
            sum_w += d

        d_max_um[idx] = h_max
        d_mean_um[idx] = 0.5 * (sum_b / kb + sum_w / kw)
        ov_rn[idx] = 0.5 * (float(in_b) / kb + float(in_w) / kw)

    return (
        b_route,
        dt_gain,
        route_changed,
        entry_changed,
        d_max_um,
        d_mean_um,
        ov_rn,
        len_ratio,
        wt_kap_mean,
        bl_kap_mean,
        wt_kap_hi_frac,
        bl_kap_hi_frac,
        wt_w_med,
        bl_w_med,
        wt_w_p10,
        bl_w_p10,
        wt_narrow_frac,
        bl_narrow_frac,
    )


def prepare_binary_mask(
    mask_array: np.ndarray,
    pixel_um: float,
    L_n_um: float = 25.0,
    nuc_width_um: float = DEFAULT_NUC_WIDTH_UM,
    crop_side_um: float = CROP_SIDE_UM,
    pore_threshold: int = 127,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Crop a 2D mask (bool pore=True or grayscale pore<=pore_threshold) and compute effective curvature."""
    arr = np.asarray(mask_array)
    if arr.ndim != 2:
        raise ValueError("mask_array must be a 2D image or boolean array.")
    height, width = arr.shape
    pixel_um = float(pixel_um)
    physical_short_edge = min(height, width) * pixel_um
    side = min(height, width, int(round(crop_side_um / pixel_um)))
    top, left = (height - side) // 2, (width - side) // 2
    crop_raw = arr[top:top + side, left:left + side]
    pore = crop_raw.astype(bool) if arr.dtype == np.bool_ else (crop_raw <= pore_threshold)
    local_width = 2.0 * ndimage.distance_transform_edt(pore) * pixel_um
    kappa, n_valid = finite_nucleus_curvature(pore, pixel_um, L_n_um)
    raw_effective_kappa = None if kappa is None else (
        kappa * expit((nuc_width_um - local_width) / NUCLEUS_WIDTH_TRANSITION_UM)
    )
    meta = dict(
        mask_height_px=height,
        mask_width_px=width,
        crop_side_px=side,
        crop_top_px=top,
        crop_left_px=left,
        actual_fov_um=side * pixel_um,
        is_sub250=physical_short_edge < crop_side_um,
        raw_short_edge_um=physical_short_edge,
        n_native_pore_pixels=int(pore.sum()),
        n_curvature_skeleton_native=n_valid,
        crop_median_W_um=float(np.median(local_width[pore])) if pore.any() else np.nan,
    )
    return pore, raw_effective_kappa, meta


def solve_mask_transport(
    mask_array: np.ndarray,
    pixel_um: float,
    lut: dict[str, np.ndarray] | None = None,
    L_n_um: float = 25.0,
    nuc_width_um: float = DEFAULT_NUC_WIDTH_UM,
    diagonal_mode: str = "OR",
    force_native: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Run bidirectional (LR, TB) weighted Eikonal transport, H3 homogenization, and Frozen-WT counterfactual."""
    if lut is None:
        lut = load_reference_speed_lut()
    pore, full_kappa, crop = prepare_binary_mask(
        mask_array, pixel_um, L_n_um=L_n_um, nuc_width_um=nuc_width_um
    )
    pixel = float(pixel_um)
    ds = 1 if force_native else max(1, int(round(TARGET_SPACING / pixel)))
    step = ds * pixel
    adaptive_pore = pore[::ds, ::ds]
    pid, yy, xx, u, v, length = connectivity(adaptive_pore, step, diagonal_mode=diagonal_mode)
    n = len(yy)
    fov = crop["actual_fov_um"]
    entry = 0.5 * pixel
    exit_length = fov - (pid.shape[0] - 1) * step - entry
    if exit_length <= 0.0:
        raise RuntimeError("Unexpected crop endpoint geometry.")
    grid = lut["kappa_um_inv"]
    kappa = None if full_kappa is None else full_kappa[::ds, ::ds][yy, xx]
    local_width = (2.0 * ndimage.distance_transform_edt(pore) * pixel)[::ds, ::ds][yy, xx]
    r_n = 0.5 * nuc_width_um

    node_speeds = {} if kappa is None else {
        sc: np.maximum(np.interp(kappa, grid, lut[f"v_{sc}_um_h"]), SPEED_FLOOR)
        for sc in SCENARIOS
    }
    rows = []
    for direction in DIRECTIONS:
        start, finish = (pid[:, 0], pid[:, -1]) if direction == "LR" else (pid[0], pid[-1])
        start, finish = start[start >= 0], finish[finish >= 0]
        reach_g, dist_g, _ = arrival(
            n, u, v, length, start, np.full(len(start), entry), finish, exit_length, predecessors=False
        )
        finite = np.isfinite(dist_g)
        spanning = bool(finite.any())
        tau = float(bounded_tau(float(np.median(dist_g[finite])), fov)) if spanning else np.nan
        rec = {
            "direction": direction,
            "spans": spanning,
            "ds": ds,
            "step_um": step,
            "actual_fov_um": fov,
            "n_pore_nodes": n,
            "n_exit_reached": int(finite.sum()),
            "tau_tort": tau,
            "fraction_pore_kappa_above_lut": float((kappa > grid[-1]).mean()) if (n and kappa is not None) else np.nan,
        }
        if not spanning or kappa is None:
            rows.append(rec)
            continue
        targets = finish[finite].astype(np.int32)
        pred_map, first_map, len_map, t_map = {}, {}, {}, {}
        for sc in SCENARIOS:
            sp = node_speeds[sc]
            costs = length / (0.5 * (sp[u] + sp[v]))
            v_harm = float(1.0 / np.mean(1.0 / sp))
            _, t_raw, pred = arrival(
                n, u, v, costs, start, entry / sp[start], finish, exit_length / sp[finish], predecessors=True
            )
            p_len, p_time, first = retrace(pred, targets, yy, xx, step, entry, exit_length, sp, SPEED_FLOOR)
            sm = summarize_paths(fov, t_raw[finite], p_len, p_time, tau, v_harm)
            rec[f"v_harm_{sc}_um_h"] = v_harm
            rec[f"H3_{sc}_um_h"] = v_harm / tau
            for k, val in sm.items():
                rec[k.format(sc)] = val
            pred_map[sc], first_map[sc], len_map[sc], t_map[sc] = pred, first, p_len, t_raw[finite]

        # Frozen-WT counterfactual: traverse WT optimal tree using Blocked local speeds
        _, t_blk_on_wt, _ = retrace(
            pred_map["wt"], targets, yy, xx, step, entry, exit_length, node_speeds["block"], SPEED_FLOOR
        )
        if np.max(t_map["block"] - t_blk_on_wt) > 1e-11:
            raise RuntimeError("Dijkstra optimality violated in counterfactual check.")
        cf = analyze_exits_numba(
            targets, pred_map["wt"], pred_map["block"],
            first_map["wt"], first_map["block"],
            yy, xx, step, t_map["block"], t_blk_on_wt,
            len_map["wt"], len_map["block"], kappa, local_width, r_n, nuc_width_um,
        )
        b_route, _, route_chg, entry_chg, d_max, d_mean, ov_rn = cf[:7]
        wt_kap_mean, bl_kap_mean = cf[8], cf[9]
        wt_w_med, bl_w_med = cf[12], cf[13]
        t_med_wt = float(np.median(t_map["wt"]))
        t_med_blk = float(np.median(t_map["block"]))
        t_med_frz = float(np.median(t_blk_on_wt))
        slow_blk = 100.0 * (1.0 - t_med_wt / t_med_blk)
        slow_frz = 100.0 * (1.0 - t_med_wt / t_med_frz)
        rec.update(
            delta_v_rescue_pct=slow_blk,
            frozen_wt_slowdown_pct=slow_frz,
            paired_reoptimization_buffer_pp=slow_frz - slow_blk,
            B_route_dir_level_pct=100.0 * (1.0 - t_med_blk / t_med_frz),
            B_route_exit_median_pct=100.0 * float(np.median(b_route)),
            fraction_routes_changed=float(np.mean(route_chg)),
            fraction_entries_changed=float(np.mean(entry_chg)),
            fraction_dmax_gt_rn=float(np.mean(d_max > r_n)),
            fraction_dmax_gt_2rn=float(np.mean(d_max > nuc_width_um)),
            median_hausdorff_um=float(np.median(d_max)),
            median_mean_sep_um=float(np.median(d_mean)),
            median_rn_overlap=float(np.median(ov_rn)),
            median_wt_path_W_um=float(np.median(wt_w_med)),
            median_blk_path_W_um=float(np.median(bl_w_med)),
            median_wt_path_kappa=float(np.median(wt_kap_mean)),
            median_blk_path_kappa=float(np.median(bl_kap_mean)),
        )
        rows.append(rec)

    df = pd.DataFrame(rows)
    spans_both = bool(df["spans"].all())
    summary = {
        **crop,
        "spans_both": spans_both,
        "diagonal_mode": diagonal_mode.upper(),
    }
    if spans_both:
        for sc in SCENARIOS:
            v_iso = float(df[f"v_eff_{sc}_um_h"].mean())
            h3_iso = float(df[f"H3_{sc}_um_h"].mean())
            summary[f"v_iso_{sc}_um_h"] = v_iso
            summary[f"H3_iso_{sc}_um_h"] = h3_iso
        summary["delta_v_rescue_iso_pct"] = 100.0 * (1.0 - summary["v_iso_block_um_h"] / summary["v_iso_wt_um_h"])
        summary["frozen_wt_slowdown_iso_pct"] = float(df["frozen_wt_slowdown_pct"].mean())
        summary["paired_reoptimization_buffer_pp"] = float(df["paired_reoptimization_buffer_pp"].mean())
    return df, summary


def generate_synthetic_ecm_mask(
    size_px: int = 312,
    pixel_um: float = 0.8,
    seed: int = 2026,
) -> np.ndarray:
    """Create a deterministic synthetic tortuous stromal-network mask (bool: True = pore).

    Combines tight oscillatory pores (favoring switch-assisted WT transport) with a
    slightly longer but wider, gentler bypass corridor so blockade induces non-trivial
    global route selection without relying on any clinical histology image.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size_px, 0:size_px].astype(np.float64)
    x_um = xx * pixel_um
    y_um = yy * pixel_um
    side_um = size_px * pixel_um
    pore = np.zeros((size_px, size_px), dtype=bool)

    # Tight highly curved central corridors (LR)
    for y0, amp, wl, hw in (
        (0.42 * side_um, 16.0, 62.0, 3.2),
        (0.56 * side_um, 15.0, 58.0, 3.0),
    ):
        yc = y0 + amp * np.sin(2.0 * np.pi * x_um / wl)
        pore |= np.abs(y_um - yc) <= hw

    # Wider, gentler meandering bypass corridors (LR)
    for y0, amp, wl, hw in (
        (0.18 * side_um, 12.0, 260.0, 6.2),
        (0.82 * side_um, 14.0, 240.0, 6.0),
    ):
        yc = y0 + amp * np.sin(2.0 * np.pi * x_um / wl + 0.4)
        pore |= np.abs(y_um - yc) <= hw

    # Cross-connecting tortuous vertical corridors (TB)
    for x0, amp, wl, hw in (
        (0.24 * side_um, 11.0, 95.0, 4.0),
        (0.50 * side_um, 17.0, 68.0, 3.2),
        (0.76 * side_um, 10.0, 120.0, 5.2),
    ):
        xc = x0 + amp * np.sin(2.0 * np.pi * y_um / wl + 0.9)
        pore |= np.abs(x_um - xc) <= hw

    # Add gentle porous-medium roughness via smoothed random field pockets
    field = ndimage.gaussian_filter(rng.normal(size=(size_px, size_px)), sigma=4.0)
    pore |= field > 1.35
    pore = ndimage.binary_closing(pore, iterations=1, border_value=1)
    return pore
