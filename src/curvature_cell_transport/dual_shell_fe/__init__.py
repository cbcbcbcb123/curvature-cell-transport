"""3D quasi-static dual-shell finite-element nuclear-envelope model (optional PyTorch backend).

Provides the full dual-shell continuum solver hierarchy that generated the constitutive
outer-envelope resultant table ``data/dual_shell_constitutive.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

__all__ = [
    "quasistatic_cell_shell_v8",
    "pressure_loaded_cell_shell_v8_1",
    "nested_nuclear_shell_v8_2",
    "continuous_channel_nested_shell_v8_4",
    "vertexwise_dual_shell_v8_6",
    "phase_resolved_br_sr_v8_6d",
    "nuclear_morphology_v8_6e",
    "morphology_calibrated_static_v8_6e",
    "static_curvature_perturbation_v8_7",
]
