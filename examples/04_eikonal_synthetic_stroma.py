"""Example 4: 2D Eikonal transport, H3 homogenization, and Frozen-WT counterfactual on a synthetic stromal mask."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from curvature_cell_transport.eikonal_transport import (
    generate_synthetic_ecm_mask,
    load_reference_speed_lut,
    solve_mask_transport,
)


def main() -> None:
    lut = load_reference_speed_lut()
    pore = generate_synthetic_ecm_mask(size_px=312, pixel_um=0.8, seed=2026)
    df, summary = solve_mask_transport(pore, pixel_um=0.8, lut=lut, diagonal_mode="OR")

    print("=== Synthetic tortuous stromal-network Eikonal benchmark ===")
    print(f"  FOV side: {summary['actual_fov_um']:.2f} um | spans both axes: {summary['spans_both']} | pore px: {summary['n_native_pore_pixels']}")
    for r in df.itertuples():
        if not r.spans:
            print(f"  [{r.direction}] does not span")
            continue
        print(f"\n  [{r.direction}] tortuosity tau_geom={r.tau_tort:.3f}, reached exits={r.n_exit_reached}")
        print(f"    WT     : v_eff={r.v_eff_wt_um_h:.3f} um/h | H3={r.H3_wt_um_h:.3f} | eta_sel={r.eta_sel_wt:.3f}")
        print(f"    Blocked: v_eff={r.v_eff_block_um_h:.3f} um/h | H3={r.H3_block_um_h:.3f} | eta_sel={r.eta_sel_block:.3f}")
        print(f"    Slowdown: actual={r.delta_v_rescue_pct:.2f}% vs Frozen-WT={r.frozen_wt_slowdown_pct:.2f}% (buffer={r.paired_reoptimization_buffer_pp:.2f} pp)")
        print(f"    Rerouting: {100*r.fraction_routes_changed:.1f}% exits changed | B_route med={r.B_route_exit_median_pct:.2f}% | d_max>r_n: {100*r.fraction_dmax_gt_rn:.1f}%")
        print(f"    Path width median: {r.median_wt_path_W_um:.2f} -> {r.median_blk_path_W_um:.2f} um | curvature: {r.median_wt_path_kappa:.4f} -> {r.median_blk_path_kappa:.4f} um^-1")


if __name__ == "__main__":
    main()
