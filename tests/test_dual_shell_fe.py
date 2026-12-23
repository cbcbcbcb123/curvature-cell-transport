"""CPU-only smoke test verifying the optional 3D dual-shell FE solver imports cleanly."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class DualShellFEImportTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "optional torch dependency not installed")
    def test_dual_shell_fe_modules_import_without_external_style_hooks(self):
        import curvature_cell_transport.dual_shell_fe  # noqa: F401
        import static_curvature_perturbation_v8_7 as v87
        import vertexwise_dual_shell_v8_6 as v86

        self.assertTrue(hasattr(v86, "VertexwiseDualShellModel"))
        self.assertTrue(hasattr(v87, "solve_continuous_curvature_study"))


if __name__ == "__main__":
    unittest.main()
