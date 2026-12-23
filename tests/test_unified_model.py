"""Unit tests for the coupled body-nucleus mechanics and conserved 3-pool actin PDE."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from curvature_cell_transport import (
    calibrate_live_lag,
    force_terms,
    load_calibration,
    load_shell,
    mechanical_state,
    observables,
    profile_from_curvature,
    reactions,
    rhs,
    simulate,
    standard_profiles,
)


class UnifiedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, _ = load_calibration()
        cls.shell = load_shell()
        cls.paths = standard_profiles(cls.shell, cls.p)

    def test_finite_nucleus_reduces_sine_peak_and_preserves_circle(self):
        for f in self.paths[:3]:
            np.testing.assert_array_equal(f.data[:, 0], f.data[:, 7])
        for f in self.paths[3:]:
            self.assertLess(f.data[:, 7].max(), 0.8 * f.data[:, 0].max())
            np.testing.assert_allclose(f.data[:, 7].mean(), f.data[:, 0].mean(), atol=1e-8)
        self.assertFalse(hasattr(self.p, "curvature_sat"))

    def test_capstan_penalizes_basal_push_and_spring_and_adaptation_needs_gate(self):
        straight, _, r50 = self.paths[:3]
        p = self.p.packed()
        s = force_terms(straight.data[0], p, 0.33, 0.0)
        r = force_terms(r50.data[0], p, 0.33, 0.0)
        on = force_terms(r50.data[0], p, 0.33, 0.65)
        self.assertLess(r[0], s[0])
        self.assertLess(r[2], s[2])
        self.assertEqual(r[1], 0.0)
        self.assertGreater(on[1], 0.0)
        self.assertGreater(on[2], r[2])
        disabled = force_terms(r50.data[0], replace(self.p, G=0.0).packed(), 0.33, 0.65)
        self.assertAlmostEqual(r[0], disabled[0])
        self.assertEqual(disabled[1], 0.0)

    def test_internal_force_cancels_and_bending_force_uses_footprint(self):
        f = self.paths[4]
        x = f.data[330]
        p = self.p.packed()
        vb, vn, _, _, _, _, _, base, active, bend = mechanical_state(x, p, 0.4, 2.0, 0.55)
        d = force_terms(x, p, 0.4, 0.55)[3]
        self.assertAlmostEqual(self.p.drag_body * vb + d * vn, base + active - bend, places=13)
        self.assertGreater(np.ptp(f.data[:, 3]), 0.0)
        self.assertEqual(self.paths[2].data[0, 3], 0.0)

    def test_nonlinear_rates_preserve_pointwise_mass_reflect_with_wall(self):
        p = self.p.packed()
        r = reactions(0.16, 0.33, 0.51, 0.48, 0.71, 0.21, p, 1.0)
        self.assertAlmostEqual(sum(r), 0.0)
        np.testing.assert_allclose(r, reactions(0.16, 0.33, 0.51, 0.48, 0.71, 0.79, p, -1.0))
        s = []
        for a in (0.16, 0.24, 0.32):
            s.append(reactions(0.18, a, 0.82 - a, 0.5, 0.8, 0.5, p)[1])
        self.assertGreater(abs(s[0] - 2 * s[1] + s[2]), 1e-4)

    def test_rhs_is_mass_conserving_and_delay_is_serial(self):
        n = 8
        f = self.paths[2]
        rng = np.random.default_rng(20261203)
        y = np.r_[1.0, 0.0, 0.64, 0.27, rng.uniform(0.10, 0.40, 3 * n)]
        output = rhs(y, f.period_um, f.data, self.p.packed(), n)
        self.assertAlmostEqual(output[4:].sum(), 0.0, places=13)
        self.assertAlmostEqual(output[3], (0.64 - 0.27) / self.p.tau2_min)
        y[2] = 0.1
        slow = rhs(y, f.period_um, f.data, self.p.packed(), n)
        self.assertGreater(output[3], 0.0)
        self.assertLess(slow[3], 0.0)

    def test_straight_motor_and_adaptive_gain_are_distinct(self):
        f = self.paths[0]
        p = self.p
        q = replace(p, G=0.25)
        r = replace(p, G=0.25, basal_motor=0.7)
        v = [simulate(f, a, n=6, dt=0.16)[2] for a in (p, q, r)]
        self.assertAlmostEqual(v[1] / v[0], 1.0, places=10)
        self.assertAlmostEqual(v[2] / v[0], 0.7, places=10)

    def test_calcium_permission_and_serial_live_lag(self):
        p = replace(self.p, calcium=0.0)
        f = self.paths[2]
        self.assertEqual(mechanical_state(f.data[0], p.packed(), 0.4, 4.0, 0.2)[2], 0.0)
        q = calibrate_live_lag(70.0, self.p)
        self.assertAlmostEqual(q.tau1_min + q.tau2_min, 70.0)
        self.assertAlmostEqual(q.tau1_min / q.tau2_min, self.p.tau1_min / self.p.tau2_min)
        self.assertEqual(replace(q, tau1_min=self.p.tau1_min, tau2_min=self.p.tau2_min), self.p)
        for invalid in (0.0, -1.0, np.nan, np.inf, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                calibrate_live_lag(invalid)

    def test_time_trajectory_positive_conservative_and_resolved(self):
        f = self.paths[4]
        runs = [simulate(f, self.p, n=n, dt=dt) for n, dt in ((6, 0.16), (12, 0.08))]
        for run in runs:
            self.assertGreater(run[1][:, 4:].min(), 0.0)
            _, mass, _ = observables(f, self.p, run)
            self.assertLess(mass, 1e-10)
        self.assertLess(abs(runs[0][2] / runs[1][2] - 1.0), 0.002)

    def test_open_finite_curvature_path(self):
        s = np.linspace(0, 65, 261)
        f = profile_from_curvature("open", s, 0.014 * np.sin(np.pi * s / 65), self.shell, self.p, shape="open")
        _, y, v, _ = simulate(f, self.p)
        self.assertGreater(v, 0.0)
        self.assertGreaterEqual(y[-1, 1], 65.0)
        self.assertLess(y[-1, 1], 66.0)

    def test_fixed_B_sampled_gain_response(self):
        st, _, r50, lmc, hmc = self.paths
        previous = None
        for g in (0.25, 0.5, 0.75, 1.0, 1.35):
            p = replace(self.p, G=g, B=1.0)
            v = [simulate(f, p, n=6, dt=0.16)[2] for f in (st, r50, lmc, hmc)]
            ratios = np.array([v[3] / v[2], v[1] / v[0]])
            if previous is not None:
                self.assertTrue(np.all(ratios > previous))
            previous = ratios


if __name__ == "__main__":
    unittest.main()
