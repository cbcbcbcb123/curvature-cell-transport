"""Mechanochemical nuclear-curvature switch and 2D Eikonal tissue-transport models.

Companion software package for:
"Curvature-dependent cell migration shapes fastest paths in tissue models"
"""

from __future__ import annotations

import json
from pathlib import Path

from .geometry import (
    DATA_DIR,
    PathProfile,
    Shell,
    chord_step_at,
    circle,
    cue,
    footprint_mean,
    load_shell,
    profile_from_curvature,
    sine,
    sine_xy,
    standard_profiles,
    turning_over_chord,
)
from .unified_model import (
    Parameters,
    calibrate_live_lag,
    force_terms,
    mechanical_state,
    metrics_sample,
    observables,
    reactions,
    rhs,
    simulate,
    steady_extension,
    time_integrate,
)


def load_calibration(path: str | Path | None = None) -> tuple[Parameters, dict]:
    """Load the shared model parameter set and metadata JSON.

    Parameters
    ----------
    path : str | Path | None
        Optional custom calibration JSON path. Defaults to ``data/calibration.json``.

    Returns
    -------
    tuple[Parameters, dict]
        Instantiated frozen ``Parameters`` dataclass and full JSON dictionary.
    """
    cal_path = DATA_DIR / "calibration.json" if path is None else Path(path)
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    return Parameters(**data["parameters"]), data


__all__ = [
    "DATA_DIR",
    "PathProfile",
    "Shell",
    "Parameters",
    "load_calibration",
    "load_shell",
    "circle",
    "sine",
    "profile_from_curvature",
    "standard_profiles",
    "turning_over_chord",
    "footprint_mean",
    "cue",
    "sine_xy",
    "chord_step_at",
    "calibrate_live_lag",
    "force_terms",
    "mechanical_state",
    "steady_extension",
    "reactions",
    "rhs",
    "time_integrate",
    "simulate",
    "metrics_sample",
    "observables",
]

__version__ = "1.0.0"
