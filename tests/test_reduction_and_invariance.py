"""Unit tests for 0D reduction, FVM W_ch = 5.911 um folds, and preload gauge invariance."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from curvature_cell_transport import load_calibration, load_shell
from curvature_cell_transport.fvm_continuation import trace_width_curve
from curvature_cell_transport.preload_invariance import verify_preload_gauge_invariance
from curvature_cell_transport.reduced_0d import check_reduction, find_singularities


class ReductionAndInvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, _ = load_calibration()
        cls.shell = load_shell()

    def test_0d_reduction_matches_rhs_quadrature(self):
        chk = check_reduction(self.p, self.shell)
        self.assertLess(chk["max_mechanical_gate_or_velocity_residual"], 1e-11)
        self.assertLess(chk["max_quadrature_reaction_residual"], 1e-11)
        self.assertLess(chk["max_a_derivative_finite_difference_error"], 1e-6)

    def test_w591_two_fold_curve_matches_0d_upper_fold(self):
        folds_0d, _ = find_singularities(self.p, self.shell, "spatial_average", "WT_folds")
        upper_0d = max(f["kappa_bar_um_inv"] for f in folds_0d)
        _, folds_fvm, _, info = trace_width_curve(5.911, self.p, self.shell)
        self.assertEqual(info["n_folds"], 2)
        self.assertLess(info["max_rhs_residual"], 1e-11)
        upper_fvm = float(folds_fvm["kappa_bar_um_inv"].max())
        rel_err = abs(upper_fvm - upper_0d) / upper_0d
        self.assertLess(rel_err, 0.007)

    def test_three_term_preload_gauge_invariance(self):
        df = verify_preload_gauge_invariance(
            parameters=self.p,
            shell=self.shell,
            widths=(10.0, 5.911),
            B_values=(1.0, 0.5),
            delta_Ns=(-0.10, +0.10, +0.25),
            n=8,
            dt_by_width={10.0: 0.08, 5.911: 0.04},
        )
        self.assertEqual(len(df), 60)
        self.assertLess(df["speed_err_um_h"].max(), 1e-12)
        self.assertLess(df["max_s2_err"].max(), 1e-12)
        self.assertLess(df["excess_n_err_nN_um"].max(), 1e-12)


if __name__ == "__main__":
    unittest.main()
