"""Example 2: Compare full-space zero-flux FVM continuation against the 0D scalar potential."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from curvature_cell_transport import load_calibration, load_shell
from curvature_cell_transport.fvm_continuation import trace_width_curve
from curvature_cell_transport.reduced_0d import check_reduction, find_singularities


def main() -> None:
    params, _ = load_calibration()
    shell = load_shell()

    print("=== 1. Verify 0D closure consistency against exact RHS quadrature ===")
    chk = check_reduction(params, shell)
    print(f"  Cases checked: {chk['cases']}")
    print(f"  Max mech/gate residual: {chk['max_mechanical_gate_or_velocity_residual']:.2e}")
    print(f"  Max reaction residual : {chk['max_quadrature_reaction_residual']:.2e}")

    print("\n=== 2. 0D scalar-potential WT folds ===")
    folds_0d, _ = find_singularities(params, shell, "spatial_average", "WT_folds")
    for i, f in enumerate(folds_0d, 1):
        print(f"  0D fold {i}: kappa_local={f['kappa_local_um_inv']:.6f}, kappa_bar30={f['kappa_bar_um_inv']:.6f}, u_a={f['axial']:.4f}")
    upper_0d = max(f["kappa_bar_um_inv"] for f in folds_0d)

    print("\n=== 3. Full-space n=24 FVM continuation at W_ch = 5.911 um ===")
    _, folds_591, iv_591, info_591 = trace_width_curve(5.911, params, shell)
    upper_591 = float(folds_591["kappa_bar_um_inv"].max())
    rel_diff_pct = 100.0 * abs(upper_591 - upper_0d) / upper_0d
    print(f"  Folds found: {info_591['n_folds']} | max RHS residual: {info_591['max_rhs_residual']:.2e}")
    for row in folds_591.itertuples():
        print(f"  FVM fold {row.fold_index} ({row.fold_direction:7s}): kappa_local={row.kappa_local_um_inv:.6f}, kappa_bar30={row.kappa_bar_um_inv:.6f}, u_a={row.axial_mean:.4f}")
    print(f"  0D vs FVM upper-fold (kappa_bar30) relative difference: {rel_diff_pct:.4f}%")
    print(f"  Phase intervals: {iv_591['phase'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
