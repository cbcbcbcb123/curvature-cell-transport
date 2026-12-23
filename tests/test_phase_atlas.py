"""Unit tests for the continuum BVP spatial phase-plane and fold solver."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from curvature_cell_transport import DATA_DIR, circle, load_calibration, load_shell
from curvature_cell_transport.phase_atlas import Equilibria, logit_means, solve_profile


class PhaseAtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, _ = load_calibration()
        cls.shell = load_shell()
        cls.geometry = circle("R50", 0.02, cls.shell, cls.p).data[0]

    def test_constrained_bvp_reconstructs_no_flux_and_total_mass(self):
        rates, density, _, profile = solve_profile(0.22, 0.39, self.geometry, self.p.packed(), 0.62)
        np.testing.assert_allclose(profile.sol([0.0, 1.0])[[1, 3]], 0.0, atol=1e-10)
        np.testing.assert_allclose(profile.sol(1.0)[4:], [0.22, 0.39], atol=1e-10)
        self.assertTrue(np.isfinite(rates).all())
        self.assertGreater(density.min(), 0.0)
        self.assertLess(profile.mass_residual, 1e-12)
        self.assertLess(profile.boundary_residual, 1e-10)

    def test_projected_axial_rate_is_non_affine_even_at_fixed_signal(self):
        a = [0.11, 0.23, 0.35]
        rates = [solve_profile(0.24, v, self.geometry, self.p.packed(), 0.62)[0][1] for v in a]
        midpoint_minus_line = rates[1] - (rates[0] + rates[2]) / 2.0
        self.assertGreater(abs(midpoint_minus_line), 2e-3)

    def test_saved_folds_are_genuine_and_nondegenerate(self):
        table = pd.read_csv(DATA_DIR / "bvp_reference_folds_W10.csv")
        self.assertGreaterEqual(len(table), 2)
        self.assertTrue((table.curvature.between(0.010, 0.020)).all())
        self.assertTrue((table.eigenvalue_abs < 5e-5).all())
        self.assertTrue((table.transversality_abs > 1e-5).all())
        self.assertTrue((table.quadratic_coefficient_abs > 1e-4).all())
        self.assertTrue((table.other_state_singular_value > 1e-4).all())
        problem = Equilibria(self.shell, self.p)
        for fold in table.itertuples():
            z = np.r_[logit_means(fold.c, fold.a), fold.signal, fold.curvature / 0.03]
            np.testing.assert_allclose(problem.equation(z), 0.0, atol=3e-7)
            eig = np.linalg.eigvals(problem.linearization(z))
            self.assertLess(np.min(np.abs(eig)), 5e-5)


if __name__ == "__main__":
    unittest.main()
