"""Unit tests for the 2D Eikonal solver, H3 homogenization, LUT parity, and Frozen-WT counterfactual."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from curvature_cell_transport import load_calibration, load_shell
from curvature_cell_transport.eikonal_transport import (
    build_speed_lut,
    generate_synthetic_ecm_mask,
    load_reference_speed_lut,
    solve_mask_transport,
)


class EikonalTransportTests(unittest.TestCase):
    def test_speed_lut_reproduces_reference_table(self):
        ref = load_reference_speed_lut()
        p, _ = load_calibration()
        shell = load_shell()
        spot_k = np.array([0.0, 0.01, 0.02, 0.04])
        built = build_speed_lut(p, shell, kappa_grid=spot_k)
        for sc in ("soft", "wt", "block"):
            expected = np.interp(spot_k, ref["kappa_um_inv"], ref[f"v_{sc}_um_h"])
            np.testing.assert_allclose(built[f"v_{sc}_um_h"], expected, atol=1e-9, rtol=0.0)

    def test_synthetic_stroma_spans_and_counterfactual_is_optimal(self):
        lut = load_reference_speed_lut()
        pore = generate_synthetic_ecm_mask(size_px=312, pixel_um=0.8, seed=2026)
        df, summary = solve_mask_transport(pore, pixel_um=0.8, lut=lut, diagonal_mode="OR")
        self.assertTrue(summary["spans_both"])
        self.assertEqual(len(df), 2)
        for r in df.itertuples():
            self.assertTrue(r.spans)
            self.assertGreaterEqual(r.tau_tort, 1.0)
            self.assertGreater(r.v_eff_wt_um_h, r.v_eff_block_um_h)
            self.assertGreaterEqual(r.paired_reoptimization_buffer_pp, -1e-12)
            self.assertGreaterEqual(r.B_route_exit_median_pct, -1e-12)
            self.assertGreater(r.fraction_routes_changed, 0.0)

        # AND diagonal connectivity sensitivity runs cleanly
        df_and, sum_and = solve_mask_transport(pore, pixel_um=0.8, lut=lut, diagonal_mode="AND")
        self.assertTrue(sum_and["spans_both"])
        self.assertEqual(len(df_and), 2)


if __name__ == "__main__":
    unittest.main()
