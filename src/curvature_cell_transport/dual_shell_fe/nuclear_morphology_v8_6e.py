#!/usr/bin/env python3
"""Shared nuclear-shape metrics and frozen experimental targets for v8.6e.

The experimental Figure 4E reconstructions and the simulated nuclear shell
must be compared with the same mesh-level definitions.  This module therefore
keeps geometry measurement separate from mechanical parameter fitting.

Sphericity and elongation are the primary calibration endpoints.  Convexity
and negative Gaussian-curvature area fraction are retained validation
endpoints: forcing the latter to match by weakening mesh regularization would
risk fitting reconstruction roughness with numerical wrinkles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from scipy.spatial import ConvexHull


@dataclass(frozen=True)
class NuclearMorphologyMetrics:
    """Mesh morphology observables for one closed nuclear shell."""

    surface_area_um2: float
    volume_um3: float
    sphericity: float
    elongation_ratio: float
    convexity_ratio: float
    negative_gaussian_area_fraction: float

    def as_record(self, prefix: str = "nuclear_") -> dict[str, float]:
        """Return flat names suitable for a CSV state record."""

        return {
            f"{prefix}{name}": float(value)
            for name, value in asdict(self).items()
        }


@dataclass(frozen=True)
class ExperimentalMorphologyTarget:
    """One frozen median/IQR target from the strict 45-nucleus cohort."""

    metric: str
    sample_count: int
    q25: float
    median: float
    q75: float
    units: str
    role: str
    source: str

    @property
    def robust_scale(self) -> float:
        """Return half-IQR with a finite lower bound."""

        return max(0.5 * (self.q75 - self.q25), 1.0e-12)

    def standardized_deviation(self, value: float) -> float:
        """Express a value's deviation from the median in half-IQR units."""

        return float((value - self.median) / self.robust_scale)


def default_experimental_morphology_targets(
) -> tuple[ExperimentalMorphologyTarget, ...]:
    """Return frozen targets derived from the strict Figure 4E cohort.

    Surface area remains in uncalibrated reconstruction coordinates and is
    diagnostic only.  The angle-deficit negative-curvature target was
    recomputed from the 45 matched PLY meshes with the same implementation
    used for simulated shells.
    """

    source_prefix = (
        "Fig4E v02 strict 45-nucleus cohort, reconstructed 2026-07-30"
    )
    return (
        ExperimentalMorphologyTarget(
            metric="surface_area_result_units2",
            sample_count=45,
            q25=3610.477771,
            median=4455.908635,
            q75=6220.792519,
            units="result units^2",
            role="diagnostic_only_unscaled",
            source=f"{source_prefix}; Fig4E1",
        ),
        ExperimentalMorphologyTarget(
            metric="sphericity",
            sample_count=45,
            q25=0.850666,
            median=0.880452,
            q75=0.905264,
            units="dimensionless",
            role="primary_calibration",
            source=f"{source_prefix}; Fig4E2",
        ),
        ExperimentalMorphologyTarget(
            metric="elongation_ratio",
            sample_count=45,
            q25=1.797035,
            median=2.047055,
            q75=2.269042,
            units="dimensionless",
            role="primary_calibration",
            source=(
                f"{source_prefix}; common area-weighted covariance "
                "recomputation"
            ),
        ),
        ExperimentalMorphologyTarget(
            metric="convexity_ratio",
            sample_count=45,
            q25=0.942450,
            median=0.961184,
            q75=0.977382,
            units="dimensionless",
            role="held_out_validation",
            source=f"{source_prefix}; matched source metrics",
        ),
        ExperimentalMorphologyTarget(
            metric="reported_negative_gaussian_area_fraction",
            sample_count=45,
            q25=0.268993,
            median=0.296076,
            q75=0.327221,
            units="fraction",
            role="reported_diagnostic",
            source=f"{source_prefix}; Fig4E3 stored curvature",
        ),
        ExperimentalMorphologyTarget(
            metric="negative_gaussian_area_fraction",
            sample_count=45,
            q25=0.360480,
            median=0.397550,
            q75=0.418651,
            units="fraction",
            role="held_out_validation",
            source=f"{source_prefix}; common angle-deficit recomputation",
        ),
    )


def target_lookup(
    targets: Iterable[ExperimentalMorphologyTarget] | None = None,
) -> dict[str, ExperimentalMorphologyTarget]:
    """Index morphology targets by their unique metric names."""

    target_values = tuple(
        default_experimental_morphology_targets()
        if targets is None
        else targets
    )
    lookup = {target.metric: target for target in target_values}
    if len(lookup) != len(target_values):
        raise ValueError("experimental morphology target names must be unique")
    return lookup


def _validate_closed_triangle_mesh(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(positions_um, dtype=float)
    triangles = np.asarray(faces, dtype=int)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions_um must have shape (vertex_count, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3)")
    if positions.shape[0] < 4 or triangles.shape[0] < 4:
        raise ValueError("a closed nuclear mesh needs at least four vertices")
    if not np.all(np.isfinite(positions)):
        raise ValueError("positions_um contains non-finite values")
    if np.min(triangles) < 0 or np.max(triangles) >= positions.shape[0]:
        raise ValueError("faces contain an out-of-range vertex index")

    edge_rows = np.vstack(
        (
            triangles[:, (0, 1)],
            triangles[:, (1, 2)],
            triangles[:, (2, 0)],
        )
    )
    edge_rows.sort(axis=1)
    _, edge_counts = np.unique(edge_rows, axis=0, return_counts=True)
    if not np.all(edge_counts == 2):
        raise ValueError("nuclear morphology requires a closed manifold mesh")
    return positions, triangles


def _face_areas(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    triangle = positions_um[faces]
    return 0.5 * np.linalg.norm(
        np.cross(
            triangle[:, 1] - triangle[:, 0],
            triangle[:, 2] - triangle[:, 0],
        ),
        axis=1,
    )


def _absolute_enclosed_volume(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> float:
    triangle = positions_um[faces]
    signed_volume = np.sum(
        np.einsum(
            "ij,ij->i",
            triangle[:, 0],
            np.cross(triangle[:, 1], triangle[:, 2]),
        )
    ) / 6.0
    return abs(float(signed_volume))


def _negative_gaussian_area_fraction(
    positions_um: np.ndarray,
    faces: np.ndarray,
    face_area: np.ndarray,
) -> float:
    """Return area-weighted negative angle-deficit fraction."""

    triangle = positions_um[faces]
    vertex_area = np.zeros(positions_um.shape[0], dtype=float)
    angle_sum = np.zeros(positions_um.shape[0], dtype=float)
    for corner in range(3):
        np.add.at(
            vertex_area,
            faces[:, corner],
            face_area / 3.0,
        )
        centre = triangle[:, corner]
        first = triangle[:, (corner + 1) % 3] - centre
        second = triangle[:, (corner + 2) % 3] - centre
        denominator = (
            np.linalg.norm(first, axis=1)
            * np.linalg.norm(second, axis=1)
        )
        cosine = np.divide(
            np.einsum("ij,ij->i", first, second),
            denominator,
            out=np.ones_like(denominator),
            where=denominator > 0.0,
        )
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        np.add.at(angle_sum, faces[:, corner], angle)
    angle_deficit = 2.0 * np.pi - angle_sum
    return float(
        np.sum(vertex_area[angle_deficit < 0.0])
        / np.sum(vertex_area)
    )


def measure_nuclear_morphology(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> NuclearMorphologyMetrics:
    """Measure one simulated or experimental closed nuclear surface."""

    positions, triangles = _validate_closed_triangle_mesh(
        positions_um,
        faces,
    )
    face_area = _face_areas(positions, triangles)
    if np.any(face_area <= 0.0):
        raise ValueError("nuclear mesh contains a degenerate triangle")
    surface_area = float(np.sum(face_area))
    volume = _absolute_enclosed_volume(positions, triangles)
    if volume <= 0.0:
        raise ValueError("nuclear mesh has non-positive enclosed volume")

    sphericity = float(
        np.pi ** (1.0 / 3.0)
        * (6.0 * volume) ** (2.0 / 3.0)
        / surface_area
    )
    vertex_area = np.zeros(positions.shape[0], dtype=float)
    for corner in range(3):
        np.add.at(
            vertex_area,
            triangles[:, corner],
            face_area / 3.0,
        )
    vertex_weight = vertex_area / np.sum(vertex_area)
    weighted_centroid = np.sum(
        positions * vertex_weight[:, np.newaxis],
        axis=0,
    )
    centred_positions = positions - weighted_centroid
    covariance = (
        (centred_positions * vertex_weight[:, np.newaxis]).T
        @ centred_positions
    )
    eigenvalues = np.sort(np.linalg.eigvalsh(covariance))
    if eigenvalues[0] <= 0.0:
        raise ValueError("nuclear mesh covariance is not positive definite")
    elongation = float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))

    hull_volume = float(ConvexHull(positions).volume)
    if hull_volume <= 0.0:
        raise ValueError("nuclear convex hull has non-positive volume")
    convexity = float(volume / hull_volume)

    return NuclearMorphologyMetrics(
        surface_area_um2=surface_area,
        volume_um3=volume,
        sphericity=sphericity,
        elongation_ratio=elongation,
        convexity_ratio=convexity,
        negative_gaussian_area_fraction=(
            _negative_gaussian_area_fraction(
                positions,
                triangles,
                face_area,
            )
        ),
    )


def aggregate_calibration_score(
    metrics: Iterable[NuclearMorphologyMetrics],
    targets: Iterable[ExperimentalMorphologyTarget] | None = None,
) -> tuple[float, dict[str, float]]:
    """Score median relaxed morphology using only primary endpoints."""

    metric_values = tuple(metrics)
    if not metric_values:
        raise ValueError("at least one morphology state is required")
    lookup = target_lookup(targets)
    medians = {
        "sphericity": float(
            np.median([value.sphericity for value in metric_values])
        ),
        "elongation_ratio": float(
            np.median(
                [value.elongation_ratio for value in metric_values]
            )
        ),
    }
    standardized = {
        metric: lookup[metric].standardized_deviation(value)
        for metric, value in medians.items()
    }
    score = float(
        np.sqrt(np.mean(np.square(tuple(standardized.values()))))
    )
    details = {
        **{f"median_{key}": value for key, value in medians.items()},
        **{
            f"standardized_deviation_{key}": value
            for key, value in standardized.items()
        },
    }
    return score, details
