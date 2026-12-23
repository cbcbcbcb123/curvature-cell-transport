#!/usr/bin/env python3
"""v8.4 corrected whole-cell model in a continuous curved microchannel.

There is no plate and no pore.  A volume-conserving, rounded capsule-shaped
cell occupies a constant 6 x 6 um sinusoidal microchannel and is continuously
constrained by its walls.  An independent nuclear-envelope/lamina shell lies
inside the cell.  Curvature changes the outer- and inner-arc surface areas;
the outer membrane--cortex tension and effective nuclear resultant are then
evaluated under a migration-pressure load.

This first corrected slice is quasi-static and geometry based.  It supplies a
valid continuous-wall boundary before adding time-dependent Stokes flow,
active cortex remodelling, or fully relaxed coupled-shell deformation.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from nested_nuclear_shell_v8_2 import NuclearShellParameters
from pressure_loaded_cell_shell_v8_1 import (
    PressureLoadedParameters,
    laplace_equivalent_tension_n_per_um,
)
from quasistatic_cell_shell_v8 import (
    cortical_tension,
    enclosed_volume_and_gradient,
    piezo1_open_probability,
    triangle_areas_and_gradients,
)


@dataclass(frozen=True)
class SinusoidalMicrochannel:
    """Constant-cross-section sinusoidal microchannel."""

    name: str
    amplitude_um: float
    period_um: float
    width_um: float = 6.0
    height_um: float = 6.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("channel name must not be empty")
        if self.amplitude_um < 0.0:
            raise ValueError("amplitude_um must be non-negative")
        if self.period_um <= 0.0:
            raise ValueError("period_um must be positive")
        if self.width_um <= 0.0 or self.height_um <= 0.0:
            raise ValueError("channel dimensions must be positive")

    @property
    def angular_frequency_per_um(self) -> float:
        return float(2.0 * np.pi / self.period_um)

    @property
    def maximum_curvature_parameter_um(self) -> float:
        return float(0.25 * self.period_um)

    @property
    def signed_maximum_curvature_per_um(self) -> float:
        return float(
            -self.amplitude_um
            * self.angular_frequency_per_um**2
        )

    @property
    def maximum_curvature_magnitude_per_um(self) -> float:
        return abs(self.signed_maximum_curvature_per_um)

    def _first_derivative(
        self,
        parameter_um: np.ndarray,
    ) -> np.ndarray:
        return (
            self.amplitude_um
            * self.angular_frequency_per_um
            * np.cos(
                self.angular_frequency_per_um * parameter_um
            )
        )

    def _second_derivative(
        self,
        parameter_um: np.ndarray,
    ) -> np.ndarray:
        return (
            -self.amplitude_um
            * self.angular_frequency_per_um**2
            * np.sin(
                self.angular_frequency_per_um * parameter_um
            )
        )

    def signed_curvature(
        self,
        parameter_um: np.ndarray,
    ) -> np.ndarray:
        first = self._first_derivative(parameter_um)
        second = self._second_derivative(parameter_um)
        return second / (1.0 + first**2) ** 1.5

    def _parameter_from_signed_arclength(
        self,
        signed_arclength_um: np.ndarray,
    ) -> np.ndarray:
        signed_arclength = np.asarray(
            signed_arclength_um,
            dtype=float,
        )
        if self.amplitude_um == 0.0:
            return (
                self.maximum_curvature_parameter_um
                + signed_arclength
            )
        maximum_distance = float(
            np.max(np.abs(signed_arclength))
        )
        parameter_half_span = max(
            12.0,
            1.8 * maximum_distance + 2.0,
        )
        parameter_grid = np.linspace(
            (
                self.maximum_curvature_parameter_um
                - parameter_half_span
            ),
            (
                self.maximum_curvature_parameter_um
                + parameter_half_span
            ),
            20001,
        )
        speed = np.sqrt(
            1.0 + self._first_derivative(parameter_grid) ** 2
        )
        arclength_grid = cumulative_trapezoid(
            speed,
            parameter_grid,
            initial=0.0,
        )
        arclength_grid -= arclength_grid[
            len(parameter_grid) // 2
        ]
        if (
            np.min(signed_arclength) < arclength_grid[0]
            or np.max(signed_arclength) > arclength_grid[-1]
        ):
            raise RuntimeError("arclength lookup does not cover cell")
        return np.interp(
            signed_arclength,
            arclength_grid,
            parameter_grid,
        )

    def map_local_points(
        self,
        local_points_um: np.ndarray,
    ) -> np.ndarray:
        """Map intrinsic ``(s, n, z)`` coordinates into the channel."""

        local_points = np.asarray(local_points_um, dtype=float)
        if local_points.ndim != 2 or local_points.shape[1] != 3:
            raise ValueError("local_points_um must have shape (N, 3)")
        parameter = self._parameter_from_signed_arclength(
            local_points[:, 0]
        )
        derivative = self._first_derivative(parameter)
        tangent_norm = np.sqrt(1.0 + derivative**2)
        normal_x = -derivative / tangent_norm
        normal_y = 1.0 / tangent_norm
        centre_x = (
            parameter - self.maximum_curvature_parameter_um
        )
        frequency = self.angular_frequency_per_um
        centre_y = (
            self.amplitude_um * np.sin(frequency * parameter)
            - self.amplitude_um
            * np.sin(
                frequency
                * self.maximum_curvature_parameter_um
            )
        )
        return np.column_stack(
            (
                centre_x + local_points[:, 1] * normal_x,
                centre_y + local_points[:, 1] * normal_y,
                local_points[:, 2],
            )
        )

    def local_axial_scale(
        self,
        local_points_um: np.ndarray,
    ) -> np.ndarray:
        """Return the tubular-coordinate Jacobian ``1-kappa*n``."""

        local_points = np.asarray(local_points_um, dtype=float)
        parameter = self._parameter_from_signed_arclength(
            local_points[:, 0]
        )
        return (
            1.0
            - self.signed_curvature(parameter)
            * local_points[:, 1]
        )

    def wall_clearance_um(
        self,
        local_points_um: np.ndarray,
    ) -> np.ndarray:
        """Return clearance to the nearest wall in the square section."""

        local_points = np.asarray(local_points_um, dtype=float)
        normal_clearance = (
            0.5 * self.width_um
            - np.abs(local_points[:, 1])
        )
        vertical_clearance = (
            0.5 * self.height_um
            - np.abs(local_points[:, 2])
        )
        return np.minimum(normal_clearance, vertical_clearance)

    def wall_penetration_um(
        self,
        local_points_um: np.ndarray,
    ) -> np.ndarray:
        return np.maximum(-self.wall_clearance_um(local_points_um), 0.0)


@dataclass(frozen=True)
class ContinuousChannelParameters:
    """Geometry and analysis settings for the corrected whole-cell model."""

    unconfined_cell_radius_um: float = 4.25
    wall_margin_um: float = 0.02
    wall_contact_tolerance_um: float = 0.05
    nuclear_cross_section_radius_um: float = 2.35
    maximum_curvature_zone_half_length_um: float = 1.0
    profile_node_count: int = 41
    azimuthal_node_count: int = 32

    def __post_init__(self) -> None:
        if self.unconfined_cell_radius_um <= 0.0:
            raise ValueError(
                "unconfined_cell_radius_um must be positive"
            )
        if self.wall_margin_um < 0.0:
            raise ValueError("wall_margin_um must be non-negative")
        if self.wall_contact_tolerance_um <= 0.0:
            raise ValueError(
                "wall_contact_tolerance_um must be positive"
            )
        if self.nuclear_cross_section_radius_um <= 0.0:
            raise ValueError(
                "nuclear_cross_section_radius_um must be positive"
            )
        if self.maximum_curvature_zone_half_length_um <= 0.0:
            raise ValueError(
                "maximum_curvature_zone_half_length_um must be positive"
            )
        if self.profile_node_count < 9:
            raise ValueError("profile_node_count must be at least 9")
        if self.azimuthal_node_count < 12:
            raise ValueError(
                "azimuthal_node_count must be at least 12"
            )


def default_microchannels() -> tuple[SinusoidalMicrochannel, ...]:
    """Return the straight, LMC, and HMC continuous channels."""

    return (
        SinusoidalMicrochannel(
            name="Straight",
            amplitude_um=0.0,
            period_um=100.0,
        ),
        SinusoidalMicrochannel(
            name="LMC",
            amplitude_um=100.0,
            period_um=200.0,
        ),
        SinusoidalMicrochannel(
            name="HMC",
            amplitude_um=50.0,
            period_um=100.0,
        ),
    )


def _triangulated_surface_faces(
    profile_node_count: int,
    azimuthal_node_count: int,
) -> np.ndarray:
    """Create the common pole-and-ring surface topology."""

    faces: list[list[int]] = []
    first_ring = np.arange(
        1,
        1 + azimuthal_node_count,
        dtype=int,
    )
    for azimuth_index in range(azimuthal_node_count):
        next_index = (
            azimuth_index + 1
        ) % azimuthal_node_count
        faces.append(
            [
                0,
                int(first_ring[next_index]),
                int(first_ring[azimuth_index]),
            ]
        )
    for profile_index in range(profile_node_count - 3):
        left_ring = np.arange(
            1 + profile_index * azimuthal_node_count,
            1 + (profile_index + 1) * azimuthal_node_count,
            dtype=int,
        )
        right_ring = left_ring + azimuthal_node_count
        for azimuth_index in range(azimuthal_node_count):
            next_index = (
                azimuth_index + 1
            ) % azimuthal_node_count
            faces.extend(
                (
                    [
                        int(left_ring[azimuth_index]),
                        int(right_ring[next_index]),
                        int(right_ring[azimuth_index]),
                    ],
                    [
                        int(left_ring[azimuth_index]),
                        int(left_ring[next_index]),
                        int(right_ring[next_index]),
                    ],
                )
            )
    right_tip_index = (
        1
        + (profile_node_count - 2)
        * azimuthal_node_count
    )
    last_ring = np.arange(
        right_tip_index - azimuthal_node_count,
        right_tip_index,
        dtype=int,
    )
    for azimuth_index in range(azimuthal_node_count):
        next_index = (
            azimuth_index + 1
        ) % azimuthal_node_count
        faces.append(
            [
                int(last_ring[azimuth_index]),
                int(last_ring[next_index]),
                right_tip_index,
            ]
        )
    return np.asarray(faces, dtype=int)


def _sphere_positions(
    radius_um: float,
    profile_node_count: int,
    azimuthal_node_count: int,
) -> np.ndarray:
    """Create an equal-area-coordinate reference sphere."""

    coordinate = np.linspace(-1.0, 1.0, profile_node_count)
    azimuth = np.linspace(
        0.0,
        2.0 * np.pi,
        azimuthal_node_count,
        endpoint=False,
    )
    vertices: list[list[float]] = [
        [-float(radius_um), 0.0, 0.0]
    ]
    for axial_coordinate in coordinate[1:-1]:
        radial_coordinate = radius_um * np.sqrt(
            max(1.0 - axial_coordinate**2, 0.0)
        )
        vertices.extend(
            [
                [
                    float(radius_um * axial_coordinate),
                    float(radial_coordinate * np.cos(angle)),
                    float(radial_coordinate * np.sin(angle)),
                ]
                for angle in azimuth
            ]
        )
    vertices.append([float(radius_um), 0.0, 0.0])
    return np.asarray(vertices, dtype=float)


def _capsule_positions(
    cylinder_length_um: float,
    cross_section_radius_um: float,
    profile_node_count: int,
    azimuthal_node_count: int,
) -> np.ndarray:
    """Create a circular capsule with rounded hemispherical ends."""

    radius = cross_section_radius_um
    cap_area = 2.0 * np.pi * radius**2
    cylinder_area = (
        2.0 * np.pi * radius * cylinder_length_um
    )
    total_area = 2.0 * cap_area + cylinder_area
    cumulative_area = np.linspace(
        0.0,
        total_area,
        profile_node_count,
    )
    axial = np.zeros(profile_node_count)
    radial_scale = np.zeros(profile_node_count)
    for index, area_value in enumerate(cumulative_area):
        if area_value <= cap_area:
            cosine = np.clip(
                1.0 - area_value / cap_area,
                0.0,
                1.0,
            )
            axial[index] = (
                -0.5 * cylinder_length_um - radius * cosine
            )
            radial_scale[index] = np.sqrt(
                max(1.0 - cosine**2, 0.0)
            )
        elif area_value >= cap_area + cylinder_area:
            remaining_area = total_area - area_value
            cosine = np.clip(
                1.0 - remaining_area / cap_area,
                0.0,
                1.0,
            )
            axial[index] = (
                0.5 * cylinder_length_um + radius * cosine
            )
            radial_scale[index] = np.sqrt(
                max(1.0 - cosine**2, 0.0)
            )
        else:
            axial[index] = (
                -0.5 * cylinder_length_um
                + (area_value - cap_area)
                / (2.0 * np.pi * radius)
            )
            radial_scale[index] = 1.0

    azimuth = np.linspace(
        0.0,
        2.0 * np.pi,
        azimuthal_node_count,
        endpoint=False,
    )
    vertices: list[list[float]] = [
        [float(axial[0]), 0.0, 0.0]
    ]
    for profile_index in range(1, profile_node_count - 1):
        local_radius = radius * radial_scale[profile_index]
        vertices.extend(
            [
                [
                    float(axial[profile_index]),
                    float(local_radius * np.cos(angle)),
                    float(local_radius * np.sin(angle)),
                ]
                for angle in azimuth
            ]
        )
    vertices.append([float(axial[-1]), 0.0, 0.0])
    return np.asarray(vertices, dtype=float)


def _positive_volume_faces(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    if enclosed_volume_and_gradient(positions_um, faces)[0] >= 0.0:
        return faces
    return faces[:, [0, 2, 1]]


def _volume_conserving_capsule(
    *,
    equivalent_sphere_radius_um: float,
    cross_section_radius_um: float,
    profile_node_count: int,
    azimuthal_node_count: int,
    faces: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Solve capsule length so its discrete mesh conserves volume."""

    target_volume = (
        4.0
        / 3.0
        * np.pi
        * equivalent_sphere_radius_um**3
    )

    def volume_residual(cylinder_length_um: float) -> float:
        positions = _capsule_positions(
            cylinder_length_um,
            cross_section_radius_um,
            profile_node_count,
            azimuthal_node_count,
        )
        volume = enclosed_volume_and_gradient(
            positions,
            faces,
        )[0]
        return float(volume - target_volume)

    cylinder_length = float(
        brentq(volume_residual, 0.0, 40.0)
    )
    positions = _capsule_positions(
        cylinder_length,
        cross_section_radius_um,
        profile_node_count,
        azimuthal_node_count,
    )
    volume = enclosed_volume_and_gradient(positions, faces)[0]
    return (
        positions,
        cylinder_length,
        float((volume - target_volume) / target_volume),
    )


def _face_centroids(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    return (
        positions_um[faces[:, 0]]
        + positions_um[faces[:, 1]]
        + positions_um[faces[:, 2]]
    ) / 3.0


def _zone_and_side_masks(
    local_positions_um: np.ndarray,
    faces: np.ndarray,
    channel: SinusoidalMicrochannel,
    half_length_um: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select the maximum-curvature wall zone and its outer/inner arcs."""

    centroids = _face_centroids(local_positions_um, faces)
    zone_mask = np.abs(centroids[:, 0]) <= half_length_um
    outer_direction = (
        1.0
        if channel.signed_maximum_curvature_per_um <= 0.0
        else -1.0
    )
    signed_normal_coordinate = (
        outer_direction * centroids[:, 1]
    )
    tolerance = 1.0e-12
    outer_mask = zone_mask & (
        signed_normal_coordinate > tolerance
    )
    inner_mask = zone_mask & (
        signed_normal_coordinate < -tolerance
    )
    if not np.any(outer_mask) or not np.any(inner_mask):
        raise RuntimeError("wall-zone outer/inner masks are empty")
    return zone_mask, outer_mask, inner_mask


@dataclass(frozen=True)
class ContinuousChannelGeometry:
    """Pressure-independent whole-cell and nuclear geometry."""

    channel: SinusoidalMicrochannel
    local_outer_positions_um: np.ndarray
    mapped_outer_positions_um: np.ndarray
    reference_outer_positions_um: np.ndarray
    local_nuclear_positions_um: np.ndarray
    mapped_nuclear_positions_um: np.ndarray
    reference_nuclear_positions_um: np.ndarray
    faces: np.ndarray
    outer_face_area_ratio: np.ndarray
    nuclear_face_area_ratio: np.ndarray
    outer_wall_zone_mask: np.ndarray
    outer_outer_arc_mask: np.ndarray
    outer_inner_arc_mask: np.ndarray
    nuclear_wall_zone_mask: np.ndarray
    nuclear_outer_arc_mask: np.ndarray
    nuclear_inner_arc_mask: np.ndarray
    outer_cylinder_length_um: float
    nuclear_cylinder_length_um: float
    outer_volume_error_fraction: float
    nuclear_volume_error_fraction: float
    minimum_mapping_jacobian: float
    minimum_wall_clearance_um: float
    maximum_wall_penetration_um: float
    wall_contact_vertex_fraction: float
    minimum_local_nucleus_to_cell_clearance_um: float


def build_continuous_channel_geometry(
    channel: SinusoidalMicrochannel,
    parameters: ContinuousChannelParameters,
    nuclear_parameters: NuclearShellParameters,
    outer_parameters: PressureLoadedParameters,
) -> ContinuousChannelGeometry:
    """Build a volume-conserving cell and nucleus inside channel walls."""

    profile_count = parameters.profile_node_count
    azimuth_count = parameters.azimuthal_node_count
    faces = _triangulated_surface_faces(
        profile_count,
        azimuth_count,
    )
    reference_outer = _sphere_positions(
        parameters.unconfined_cell_radius_um,
        profile_count,
        azimuth_count,
    )
    faces = _positive_volume_faces(reference_outer, faces)
    cross_section_radius = (
        0.5 * min(channel.width_um, channel.height_um)
        - parameters.wall_margin_um
    )
    if cross_section_radius <= 0.0:
        raise ValueError("wall margin closes the channel")
    if (
        parameters.nuclear_cross_section_radius_um
        >= cross_section_radius
    ):
        raise ValueError("nuclear cross-section does not fit in cell")
    (
        local_outer,
        outer_cylinder_length,
        outer_volume_error,
    ) = _volume_conserving_capsule(
        equivalent_sphere_radius_um=(
            parameters.unconfined_cell_radius_um
        ),
        cross_section_radius_um=cross_section_radius,
        profile_node_count=profile_count,
        azimuthal_node_count=azimuth_count,
        faces=faces,
    )
    reference_nuclear = _sphere_positions(
        nuclear_parameters.equivalent_radius_um,
        profile_count,
        azimuth_count,
    )
    (
        local_nuclear,
        nuclear_cylinder_length,
        nuclear_volume_error,
    ) = _volume_conserving_capsule(
        equivalent_sphere_radius_um=(
            nuclear_parameters.equivalent_radius_um
        ),
        cross_section_radius_um=(
            parameters.nuclear_cross_section_radius_um
        ),
        profile_node_count=profile_count,
        azimuthal_node_count=azimuth_count,
        faces=faces,
    )
    mapped_outer = channel.map_local_points(local_outer)
    mapped_nuclear = channel.map_local_points(local_nuclear)
    reference_outer_area = triangle_areas_and_gradients(
        reference_outer,
        faces,
    )[0]
    reference_nuclear_area = triangle_areas_and_gradients(
        reference_nuclear,
        faces,
    )[0]
    outer_area_ratio = (
        triangle_areas_and_gradients(mapped_outer, faces)[0]
        / reference_outer_area
    )
    nuclear_area_ratio = (
        triangle_areas_and_gradients(mapped_nuclear, faces)[0]
        / reference_nuclear_area
    )
    if (
        np.min(outer_area_ratio) <= 0.0
        or np.min(nuclear_area_ratio) <= 0.0
    ):
        raise RuntimeError("mapped surface contains an inverted face")
    if np.max(outer_area_ratio) >= (
        outer_parameters.maximum_area_ratio
    ):
        raise RuntimeError(
            "outer shell reaches the cortical area singularity"
        )
    (
        outer_zone,
        outer_outer_arc,
        outer_inner_arc,
    ) = _zone_and_side_masks(
        local_outer,
        faces,
        channel,
        parameters.maximum_curvature_zone_half_length_um,
    )
    (
        nuclear_zone,
        nuclear_outer_arc,
        nuclear_inner_arc,
    ) = _zone_and_side_masks(
        local_nuclear,
        faces,
        channel,
        parameters.maximum_curvature_zone_half_length_um,
    )
    wall_clearance = channel.wall_clearance_um(local_outer)
    wall_penetration = channel.wall_penetration_um(local_outer)
    minimum_jacobian = float(
        min(
            np.min(channel.local_axial_scale(local_outer)),
            np.min(channel.local_axial_scale(local_nuclear)),
        )
    )
    if minimum_jacobian <= 0.0:
        raise RuntimeError("continuous-channel map is not injective")
    mapped_outer_volume = enclosed_volume_and_gradient(
        mapped_outer,
        faces,
    )[0]
    mapped_nuclear_volume = enclosed_volume_and_gradient(
        mapped_nuclear,
        faces,
    )[0]
    target_outer_volume = (
        4.0
        / 3.0
        * np.pi
        * parameters.unconfined_cell_radius_um**3
    )
    target_nuclear_volume = (
        4.0
        / 3.0
        * np.pi
        * nuclear_parameters.equivalent_radius_um**3
    )
    return ContinuousChannelGeometry(
        channel=channel,
        local_outer_positions_um=local_outer,
        mapped_outer_positions_um=mapped_outer,
        reference_outer_positions_um=reference_outer,
        local_nuclear_positions_um=local_nuclear,
        mapped_nuclear_positions_um=mapped_nuclear,
        reference_nuclear_positions_um=reference_nuclear,
        faces=faces,
        outer_face_area_ratio=outer_area_ratio,
        nuclear_face_area_ratio=nuclear_area_ratio,
        outer_wall_zone_mask=outer_zone,
        outer_outer_arc_mask=outer_outer_arc,
        outer_inner_arc_mask=outer_inner_arc,
        nuclear_wall_zone_mask=nuclear_zone,
        nuclear_outer_arc_mask=nuclear_outer_arc,
        nuclear_inner_arc_mask=nuclear_inner_arc,
        outer_cylinder_length_um=outer_cylinder_length,
        nuclear_cylinder_length_um=nuclear_cylinder_length,
        outer_volume_error_fraction=float(
            (mapped_outer_volume - target_outer_volume)
            / target_outer_volume
        ),
        nuclear_volume_error_fraction=float(
            (mapped_nuclear_volume - target_nuclear_volume)
            / target_nuclear_volume
        ),
        minimum_mapping_jacobian=minimum_jacobian,
        minimum_wall_clearance_um=float(
            max(np.min(wall_clearance), 0.0)
        ),
        maximum_wall_penetration_um=float(
            max(np.max(wall_penetration), 0.0)
        ),
        wall_contact_vertex_fraction=float(
            np.mean(
                wall_clearance
                <= parameters.wall_contact_tolerance_um
            )
        ),
        minimum_local_nucleus_to_cell_clearance_um=float(
            cross_section_radius
            - parameters.nuclear_cross_section_radius_um
        ),
    )


@dataclass(frozen=True)
class ContinuousChannelState:
    """One migration-pressure state in a continuous microchannel."""

    geometry: ContinuousChannelGeometry
    pressure_drop_pa: float
    outer_face_tension_n_per_um: np.ndarray
    nuclear_face_signed_resultant_n_per_um: np.ndarray
    nuclear_face_tensile_resultant_n_per_um: np.ndarray
    nuclear_face_piezo1_probability: np.ndarray

    @property
    def channel(self) -> SinusoidalMicrochannel:
        return self.geometry.channel

    @property
    def maximum_wall_penetration_um(self) -> float:
        return self.geometry.maximum_wall_penetration_um

    @property
    def wall_zone_peak_outer_tension_n_per_um(self) -> float:
        return float(
            np.max(
                self.outer_face_tension_n_per_um[
                    self.geometry.outer_wall_zone_mask
                ]
            )
        )

    @property
    def outer_arc_mean_outer_tension_n_per_um(self) -> float:
        return float(
            np.mean(
                self.outer_face_tension_n_per_um[
                    self.geometry.outer_outer_arc_mask
                ]
            )
        )

    @property
    def inner_arc_mean_outer_tension_n_per_um(self) -> float:
        return float(
            np.mean(
                self.outer_face_tension_n_per_um[
                    self.geometry.outer_inner_arc_mask
                ]
            )
        )

    @property
    def outer_membrane_outer_inner_tension_ratio(self) -> float:
        denominator = self.inner_arc_mean_outer_tension_n_per_um
        if denominator <= 0.0:
            return float("nan")
        return (
            self.outer_arc_mean_outer_tension_n_per_um
            / denominator
        )

    @property
    def wall_zone_peak_nuclear_resultant_n_per_um(self) -> float:
        return float(
            np.max(
                self.nuclear_face_tensile_resultant_n_per_um[
                    self.geometry.nuclear_wall_zone_mask
                ]
            )
        )

    @property
    def outer_arc_mean_nuclear_resultant_n_per_um(self) -> float:
        return float(
            np.mean(
                self.nuclear_face_signed_resultant_n_per_um[
                    self.geometry.nuclear_outer_arc_mask
                ]
            )
        )

    @property
    def inner_arc_mean_nuclear_resultant_n_per_um(self) -> float:
        return float(
            np.mean(
                self.nuclear_face_signed_resultant_n_per_um[
                    self.geometry.nuclear_inner_arc_mask
                ]
            )
        )

    @property
    def nuclear_outer_inner_resultant_ratio(self) -> float:
        denominator = self.inner_arc_mean_nuclear_resultant_n_per_um
        if denominator <= 0.0:
            return float("nan")
        return (
            self.outer_arc_mean_nuclear_resultant_n_per_um
            / denominator
        )

    @property
    def wall_zone_peak_nuclear_piezo1_probability(self) -> float:
        return float(
            np.max(
                self.nuclear_face_piezo1_probability[
                    self.geometry.nuclear_wall_zone_mask
                ]
            )
        )

    @property
    def outer_arc_mean_nuclear_piezo1_probability(self) -> float:
        return float(
            np.mean(
                self.nuclear_face_piezo1_probability[
                    self.geometry.nuclear_outer_arc_mask
                ]
            )
        )

    @property
    def inner_arc_mean_nuclear_piezo1_probability(self) -> float:
        return float(
            np.mean(
                self.nuclear_face_piezo1_probability[
                    self.geometry.nuclear_inner_arc_mask
                ]
            )
        )


def _build_pressure_state(
    geometry: ContinuousChannelGeometry,
    pressure_drop_pa: float,
    parameters: ContinuousChannelParameters,
    nuclear_parameters: NuclearShellParameters,
    outer_parameters: PressureLoadedParameters,
) -> ContinuousChannelState:
    pressure_increment = laplace_equivalent_tension_n_per_um(
        pressure_drop_pa=pressure_drop_pa,
        effective_radius_um=parameters.unconfined_cell_radius_um,
    )
    passive_outer_tension = np.maximum(
        cortical_tension(
            geometry.outer_face_area_ratio,
            outer_parameters.initial_cortical_tension_n_per_um,
            outer_parameters.maximum_area_ratio,
        ),
        0.0,
    )
    outer_tension = passive_outer_tension + pressure_increment
    nuclear_pressure_increment = (
        nuclear_parameters.cytoplasmic_pressure_transmission
        * (pressure_drop_pa / 1000.0)
        * nuclear_parameters.equivalent_radius_um
        / 2.0
    )
    nuclear_signed = (
        nuclear_parameters.effective_modulus_n_per_um
        * nuclear_parameters.baseline_tensile_strain
        + 0.5
        * nuclear_parameters.effective_modulus_n_per_um
        * np.log(geometry.nuclear_face_area_ratio)
        + nuclear_pressure_increment
    )
    nuclear_tensile = np.maximum(nuclear_signed, 0.0)
    nuclear_probability = piezo1_open_probability(
        nuclear_tensile,
        half_activation_tension_n_per_um=(
            nuclear_parameters
            .piezo1_half_activation_tension_n_per_um
        ),
        slope_n_per_um=(
            nuclear_parameters.piezo1_activation_slope_n_per_um
        ),
    )
    return ContinuousChannelState(
        geometry=geometry,
        pressure_drop_pa=float(pressure_drop_pa),
        outer_face_tension_n_per_um=outer_tension,
        nuclear_face_signed_resultant_n_per_um=nuclear_signed,
        nuclear_face_tensile_resultant_n_per_um=nuclear_tensile,
        nuclear_face_piezo1_probability=nuclear_probability,
    )


def solve_continuous_channel_sweep(
    channels: tuple[SinusoidalMicrochannel, ...]
    | list[SinusoidalMicrochannel],
    parameters: ContinuousChannelParameters,
    nuclear_parameters: NuclearShellParameters,
    outer_parameters: PressureLoadedParameters,
    *,
    pressure_drops_pa: list[float] | np.ndarray,
) -> list[ContinuousChannelState]:
    """Evaluate continuous-wall geometries over a pressure sequence."""

    if not channels:
        raise ValueError("channels must not be empty")
    channel_names = [channel.name for channel in channels]
    if len(set(channel_names)) != len(channel_names):
        raise ValueError("channel names must be unique")
    pressure_values = np.asarray(pressure_drops_pa, dtype=float)
    if (
        pressure_values.ndim != 1
        or len(pressure_values) == 0
        or np.any(pressure_values < 0.0)
        or np.any(np.diff(pressure_values) <= 0.0)
    ):
        raise ValueError(
            "pressure_drops_pa must be a strictly increasing "
            "non-negative sequence"
        )
    geometries = [
        build_continuous_channel_geometry(
            channel,
            parameters,
            nuclear_parameters,
            outer_parameters,
        )
        for channel in channels
    ]
    return [
        _build_pressure_state(
            geometry,
            float(pressure_drop_pa),
            parameters,
            nuclear_parameters,
            outer_parameters,
        )
        for geometry in geometries
        for pressure_drop_pa in pressure_values
    ]


def estimate_wall_constrained_pressure_window_pa(
    states: list[ContinuousChannelState],
    channel_name: str,
    *,
    lower_tension_n_per_um: float = 0.7,
    upper_tension_n_per_um: float = 1.4,
) -> tuple[float, float]:
    """Interpolate the target tension window in the wall-contact zone."""

    selected = [
        state
        for state in states
        if state.channel.name == channel_name
    ]
    if not selected:
        raise ValueError(f"unknown channel: {channel_name}")
    selected.sort(key=lambda state: state.pressure_drop_pa)
    pressure = np.array(
        [state.pressure_drop_pa for state in selected]
    )
    tension = np.array(
        [
            state.wall_zone_peak_outer_tension_n_per_um
            for state in selected
        ]
    )
    if np.any(np.diff(tension) < -1.0e-12):
        raise RuntimeError("wall-zone tension is not monotonic")
    if (
        lower_tension_n_per_um < tension[0]
        or upper_tension_n_per_um > tension[-1]
    ):
        raise ValueError("pressure states do not bracket target tension")
    return (
        float(np.interp(lower_tension_n_per_um, tension, pressure)),
        float(np.interp(upper_tension_n_per_um, tension, pressure)),
    )


def continuous_channel_state_record(
    state: ContinuousChannelState,
) -> dict[str, float | str]:
    """Flatten one continuous-channel state with unit-labelled fields."""

    geometry = state.geometry
    return {
        "channel": state.channel.name,
        "amplitude_um": state.channel.amplitude_um,
        "period_um": state.channel.period_um,
        "channel_width_um": state.channel.width_um,
        "channel_height_um": state.channel.height_um,
        "maximum_curvature_per_um": (
            state.channel.maximum_curvature_magnitude_per_um
        ),
        "pressure_drop_Pa": state.pressure_drop_pa,
        "wall_zone_peak_outer_tension_nN_per_um": (
            state.wall_zone_peak_outer_tension_n_per_um
        ),
        "outer_arc_mean_outer_tension_nN_per_um": (
            state.outer_arc_mean_outer_tension_n_per_um
        ),
        "inner_arc_mean_outer_tension_nN_per_um": (
            state.inner_arc_mean_outer_tension_n_per_um
        ),
        "outer_membrane_outer_inner_tension_ratio": (
            state.outer_membrane_outer_inner_tension_ratio
        ),
        "wall_zone_peak_nuclear_resultant_nN_per_um": (
            state.wall_zone_peak_nuclear_resultant_n_per_um
        ),
        "outer_arc_mean_nuclear_resultant_nN_per_um": (
            state.outer_arc_mean_nuclear_resultant_n_per_um
        ),
        "inner_arc_mean_nuclear_resultant_nN_per_um": (
            state.inner_arc_mean_nuclear_resultant_n_per_um
        ),
        "nuclear_outer_inner_resultant_ratio": (
            state.nuclear_outer_inner_resultant_ratio
        ),
        "wall_zone_peak_nuclear_piezo1_proxy_probability": (
            state.wall_zone_peak_nuclear_piezo1_probability
        ),
        "outer_arc_mean_nuclear_piezo1_proxy_probability": (
            state.outer_arc_mean_nuclear_piezo1_probability
        ),
        "inner_arc_mean_nuclear_piezo1_proxy_probability": (
            state.inner_arc_mean_nuclear_piezo1_probability
        ),
        "outer_cylinder_length_um": (
            geometry.outer_cylinder_length_um
        ),
        "nuclear_cylinder_length_um": (
            geometry.nuclear_cylinder_length_um
        ),
        "outer_volume_error_fraction": (
            geometry.outer_volume_error_fraction
        ),
        "nuclear_volume_error_fraction": (
            geometry.nuclear_volume_error_fraction
        ),
        "minimum_mapping_jacobian": (
            geometry.minimum_mapping_jacobian
        ),
        "minimum_wall_clearance_um": (
            geometry.minimum_wall_clearance_um
        ),
        "maximum_wall_penetration_um": (
            geometry.maximum_wall_penetration_um
        ),
        "wall_contact_vertex_fraction": (
            geometry.wall_contact_vertex_fraction
        ),
        "minimum_local_nucleus_to_cell_clearance_um": (
            geometry.minimum_local_nucleus_to_cell_clearance_um
        ),
    }


def write_continuous_channel_outputs(
    states: list[ContinuousChannelState],
    parameters: ContinuousChannelParameters,
    nuclear_parameters: NuclearShellParameters,
    outer_parameters: PressureLoadedParameters,
    output_prefix: Path,
) -> tuple[Path, Path, Path]:
    """Write summary, full arrays, and parameter provenance."""

    if not states:
        raise ValueError("states must not be empty")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    records = [
        continuous_channel_state_record(state)
        for state in states
    ]
    summary_path = output_prefix.with_name(
        f"{output_prefix.name}_summary.csv"
    )
    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)

    channel_names = list(
        dict.fromkeys(state.channel.name for state in states)
    )
    states_by_channel = {
        channel_name: [
            state
            for state in states
            if state.channel.name == channel_name
        ]
        for channel_name in channel_names
    }
    pressure_values = np.array(
        [
            state.pressure_drop_pa
            for state in states_by_channel[channel_names[0]]
        ]
    )
    for channel_name in channel_names:
        if not np.array_equal(
            np.array(
                [
                    state.pressure_drop_pa
                    for state in states_by_channel[channel_name]
                ]
            ),
            pressure_values,
        ):
            raise AssertionError("channels do not share pressure grid")
    states_path = output_prefix.with_name(
        f"{output_prefix.name}_states.npz"
    )
    np.savez_compressed(
        states_path,
        channel_names=np.array(channel_names),
        pressure_drop_Pa=pressure_values,
        maximum_curvature_per_um=np.array(
            [
                states_by_channel[channel_name][0]
                .channel.maximum_curvature_magnitude_per_um
                for channel_name in channel_names
            ]
        ),
        faces=states[0].geometry.faces,
        local_outer_positions_um=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.local_outer_positions_um
                for channel_name in channel_names
            ]
        ),
        mapped_outer_positions_um=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.mapped_outer_positions_um
                for channel_name in channel_names
            ]
        ),
        local_nuclear_positions_um=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.local_nuclear_positions_um
                for channel_name in channel_names
            ]
        ),
        mapped_nuclear_positions_um=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.mapped_nuclear_positions_um
                for channel_name in channel_names
            ]
        ),
        outer_face_area_ratio=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.outer_face_area_ratio
                for channel_name in channel_names
            ]
        ),
        nuclear_face_area_ratio=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.nuclear_face_area_ratio
                for channel_name in channel_names
            ]
        ),
        outer_face_tension_nN_per_um=np.stack(
            [
                np.stack(
                    [
                        state.outer_face_tension_n_per_um
                        for state in states_by_channel[channel_name]
                    ]
                )
                for channel_name in channel_names
            ]
        ),
        nuclear_face_signed_resultant_nN_per_um=np.stack(
            [
                np.stack(
                    [
                        state
                        .nuclear_face_signed_resultant_n_per_um
                        for state in states_by_channel[channel_name]
                    ]
                )
                for channel_name in channel_names
            ]
        ),
        nuclear_face_piezo1_proxy_probability=np.stack(
            [
                np.stack(
                    [
                        state.nuclear_face_piezo1_probability
                        for state in states_by_channel[channel_name]
                    ]
                )
                for channel_name in channel_names
            ]
        ),
        outer_wall_zone_mask=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.outer_wall_zone_mask
                for channel_name in channel_names
            ]
        ),
        nuclear_wall_zone_mask=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.nuclear_wall_zone_mask
                for channel_name in channel_names
            ]
        ),
        nuclear_outer_arc_mask=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.nuclear_outer_arc_mask
                for channel_name in channel_names
            ]
        ),
        nuclear_inner_arc_mask=np.stack(
            [
                states_by_channel[channel_name][0]
                .geometry.nuclear_inner_arc_mask
                for channel_name in channel_names
            ]
        ),
    )

    parameter_path = output_prefix.with_name(
        f"{output_prefix.name}_parameters.csv"
    )
    parameter_rows: list[tuple[str, float | int | str]] = [
        (
            f"continuous_channel.{descriptor.name}",
            getattr(parameters, descriptor.name),
        )
        for descriptor in fields(parameters)
    ]
    parameter_rows.extend(
        (
            f"nuclear_shell.{descriptor.name}",
            getattr(nuclear_parameters, descriptor.name),
        )
        for descriptor in fields(nuclear_parameters)
    )
    parameter_rows.extend(
        (
            f"outer_load.{descriptor.name}",
            getattr(outer_parameters, descriptor.name),
        )
        for descriptor in fields(outer_parameters)
    )
    for channel_name in channel_names:
        channel = states_by_channel[channel_name][0].channel
        parameter_rows.extend(
            (
                f"microchannel.{channel_name}.{descriptor.name}",
                getattr(channel, descriptor.name),
            )
            for descriptor in fields(channel)
        )
    parameter_rows.extend(
        (
            (
                "interpretation.boundary",
                "continuous square microchannel walls; no plate and no pore",
            ),
            (
                "interpretation.analysis_zone",
                "plus/minus 1 um around the maximum-curvature section",
            ),
            (
                "interpretation.pressure",
                "migration-pressure load with Young-Laplace "
                "effective tension increment",
            ),
            (
                "interpretation.transmission",
                "full cytoplasmic pressure transmission is an "
                "upper-bound scenario",
            ),
            (
                "interpretation.limit",
                "fixed capsule geometry; no Stokes flow or dynamic "
                "coupled-shell relaxation",
            ),
        )
    )
    with parameter_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("parameter", "value"))
        writer.writerows(parameter_rows)
    return summary_path, states_path, parameter_path


def run_default_continuous_channel_study(
    *,
    output_directory: Path,
) -> tuple[
    list[ContinuousChannelState],
    tuple[Path, Path, Path],
]:
    """Run the formal corrected Straight/LMC/HMC study."""

    parameters = ContinuousChannelParameters()
    nuclear_parameters = NuclearShellParameters()
    outer_parameters = PressureLoadedParameters()
    pressure_values = np.unique(
        np.concatenate(
            (
                np.arange(0.0, 700.0 + 25.0, 25.0),
                np.array([307.0, 636.0]),
            )
        )
    )
    states = solve_continuous_channel_sweep(
        default_microchannels(),
        parameters,
        nuclear_parameters,
        outer_parameters,
        pressure_drops_pa=pressure_values,
    )
    paths = write_continuous_channel_outputs(
        states,
        parameters,
        nuclear_parameters,
        outer_parameters,
        output_directory
        / "v8_4_continuous_channel_nested_shell",
    )
    return states, paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the corrected v8.4 whole-cell continuous-channel model."
        )
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    arguments = parser.parse_args()
    states, paths = run_default_continuous_channel_study(
        output_directory=arguments.output_directory,
    )
    print("v8.4 continuous-channel pressure windows:")
    for channel in default_microchannels():
        lower_pressure, upper_pressure = (
            estimate_wall_constrained_pressure_window_pa(
                states,
                channel.name,
            )
        )
        state_636 = next(
            state
            for state in states
            if (
                state.channel.name == channel.name
                and abs(state.pressure_drop_pa - 636.0)
                < 1.0e-12
            )
        )
        print(
            f"  {channel.name}: kappa="
            f"{channel.maximum_curvature_magnitude_per_um:.4f} "
            f"1/um, pressure={lower_pressure:.1f}--"
            f"{upper_pressure:.1f} Pa, membrane peak="
            f"{state_636.wall_zone_peak_outer_tension_n_per_um:.3f}, "
            f"nuclear outer/inner="
            f"{state_636.nuclear_outer_inner_resultant_ratio:.3f}, "
            f"Piezo1 peak="
            f"{state_636.wall_zone_peak_nuclear_piezo1_probability:.3f}"
        )
    print("Outputs:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
