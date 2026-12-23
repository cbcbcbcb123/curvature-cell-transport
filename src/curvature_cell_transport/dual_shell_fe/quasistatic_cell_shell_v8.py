#!/usr/bin/env python3
"""Quasi-static effective PMN membrane-cortex shell at a rounded aperture.

This first v8 slice follows the reduced mechanical ingredients described by
Mukhopadhyay et al. (Immunity, 2024, DOI: 10.1016/j.immuni.2023.11.007):
an initially spherical 8.5-um cell, an effective area-dependent
membrane-cortex tension law, an incompressible interior, and a rigid circular
aperture with a rounded lip.

The publication path uses an axisymmetric surface-of-revolution benchmark for
the straight circular aperture.  It reports the entry stable branch, a
reflection-symmetric two-lobe transition state, and the mirrored exit branch;
gaps are retained where the passive quasi-static system snap-throughs.  The
general triangulated 3D class remains in this module for gradient-checked
development, but it is not used for the v8 figure until its tangential
remeshing problem is solved.  This v8 slice does not yet include the paper's
Stokes-flow boundary-element solver, time-dependent hydrodynamics, curved
channels, or an explicit nucleus.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


# Optional plotting style hooks removed for standalone open-source distribution.
DEFAULT_STYLE = None
StyleOverride = None
StyleSpec = None
apply_axes_style = None
export_figure = None


@dataclass(frozen=True)
class CellShellParameters:
    """Physical and numerical parameters for the v8 first slice."""

    cell_diameter_um: float = 8.5
    initial_cortical_tension_n_per_um: float = 0.035
    maximum_area_ratio: float = 2.0
    volume_stiffness_n_per_um2: float = 100.0
    contact_stiffness_n_per_um3: float = 200.0
    contact_smoothing_um: float = 0.04
    axial_control_stiffness_n_per_um: float = 1000.0
    transverse_control_stiffness_n_per_um: float = 2.0
    mesh_edge_stiffness_n_per_um: float = 0.001
    constitutive_barrier_n_per_um: float = 20.0
    piezo1_half_activation_tension_n_per_um: float = 1.4
    piezo1_activation_slope_n_per_um: float = 0.7
    mesh_refinement: int = 2


@dataclass(frozen=True)
class RoundedAperture:
    """Axisymmetric rigid plate with a circular pore and rounded inner lip."""

    pore_diameter_um: float
    plate_thickness_um: float
    edge_radius_um: float

    def __post_init__(self) -> None:
        if self.pore_diameter_um <= 0.0:
            raise ValueError("pore_diameter_um must be positive")
        if self.plate_thickness_um <= 0.0:
            raise ValueError("plate_thickness_um must be positive")
        if not 0.0 < self.edge_radius_um <= 0.5 * self.plate_thickness_um:
            raise ValueError(
                "edge_radius_um must lie in (0, plate_thickness_um / 2]"
            )

    @property
    def pore_radius_um(self) -> float:
        return 0.5 * self.pore_diameter_um

    def penetration_and_gradient(
        self,
        points_um: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return positive penetration into the solid and its spatial gradient."""

        points = np.asarray(points_um, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points_um must have shape (n, 3)")

        x_coordinate = points[:, 0]
        radial_coordinate = np.linalg.norm(points[:, 1:3], axis=1)
        absolute_x = np.abs(x_coordinate)
        sign_x = np.sign(x_coordinate)

        half_thickness = 0.5 * self.plate_thickness_um
        straight_half_length = half_thickness - self.edge_radius_um
        lip_center_radius = self.pore_radius_um + self.edge_radius_um

        penetration = np.empty(len(points), dtype=float)
        gradient = np.zeros_like(points)

        below_lip_center = radial_coordinate < lip_center_radius
        beside_straight_bore = (
            below_lip_center & (absolute_x <= straight_half_length)
        )
        around_rounded_lip = below_lip_center & ~beside_straight_bore
        beside_plate_face = ~below_lip_center

        if np.any(beside_straight_bore):
            penetration[beside_straight_bore] = (
                radial_coordinate[beside_straight_bore]
                - self.pore_radius_um
            )
            radial_safe = np.maximum(
                radial_coordinate[beside_straight_bore],
                1.0e-15,
            )
            gradient[beside_straight_bore, 1:3] = (
                points[beside_straight_bore, 1:3]
                / radial_safe[:, np.newaxis]
            )

        if np.any(around_rounded_lip):
            axial_offset = (
                absolute_x[around_rounded_lip] - straight_half_length
            )
            radial_offset = (
                radial_coordinate[around_rounded_lip] - lip_center_radius
            )
            distance_to_lip_center = np.sqrt(
                axial_offset**2 + radial_offset**2
            )
            distance_safe = np.maximum(distance_to_lip_center, 1.0e-15)
            penetration[around_rounded_lip] = (
                self.edge_radius_um - distance_to_lip_center
            )
            gradient[around_rounded_lip, 0] = (
                -axial_offset / distance_safe * sign_x[around_rounded_lip]
            )
            radial_derivative = -radial_offset / distance_safe
            radial_safe = np.maximum(
                radial_coordinate[around_rounded_lip],
                1.0e-15,
            )
            gradient[around_rounded_lip, 1:3] = (
                radial_derivative[:, np.newaxis]
                * points[around_rounded_lip, 1:3]
                / radial_safe[:, np.newaxis]
            )

        if np.any(beside_plate_face):
            penetration[beside_plate_face] = (
                half_thickness - absolute_x[beside_plate_face]
            )
            gradient[beside_plate_face, 0] = -sign_x[beside_plate_face]

        return penetration, gradient


@dataclass(frozen=True)
class CellShellSolution:
    """Observable result from one quasi-static controlled cell position."""

    target_x_um: float
    positions_um: np.ndarray
    faces: np.ndarray
    face_area_ratio: np.ndarray
    face_tension_n_per_um: np.ndarray
    vertex_tension_n_per_um: np.ndarray
    vertex_piezo1_open_probability: np.ndarray
    volume_um3: float
    volume_error_fraction: float
    internal_pressure_n_per_um2: float
    axial_reaction_force_n: float
    maximum_contact_penetration_um: float
    total_energy_n_um: float
    converged: bool
    iterations: int
    gradient_inf_norm_n: float


def cortical_tension(
    area_ratio: np.ndarray | float,
    initial_tension_n_per_um: float,
    maximum_area_ratio: float = 2.0,
) -> np.ndarray:
    """Return the effective isotropic cortical tension for area ratio ``J``."""

    ratio = np.asarray(area_ratio, dtype=float)
    return initial_tension_n_per_um * (
        1.0
        + 1.0 / (maximum_area_ratio - ratio)
        - 1.0 / ratio
    )


def surface_energy_density(
    area_ratio: np.ndarray | float,
    initial_tension_n_per_um: float,
    maximum_area_ratio: float = 2.0,
) -> np.ndarray:
    """Return surface energy per reference area, with zero at ``J = 1``."""

    ratio = np.asarray(area_ratio, dtype=float)
    return initial_tension_n_per_um * (
        ratio
        - 1.0
        - np.log(
            (maximum_area_ratio - ratio)
            / (maximum_area_ratio - 1.0)
        )
        - np.log(ratio)
    )


def piezo1_open_probability(
    tension_n_per_um: np.ndarray | float,
    *,
    half_activation_tension_n_per_um: float,
    slope_n_per_um: float,
) -> np.ndarray:
    """Map tensile stress to a phenomenological Piezo1 gating proxy."""

    if slope_n_per_um <= 0.0:
        raise ValueError("slope_n_per_um must be positive")
    tension = np.asarray(tension_n_per_um, dtype=float)
    return expit(
        (
            tension - half_activation_tension_n_per_um
        )
        / slope_n_per_um
    )


def make_icosphere(
    radius_um: float,
    refinement: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a consistently oriented triangular sphere."""

    golden_ratio = (1.0 + np.sqrt(5.0)) / 2.0
    vertices = np.array(
        [
            [-1, golden_ratio, 0],
            [1, golden_ratio, 0],
            [-1, -golden_ratio, 0],
            [1, -golden_ratio, 0],
            [0, -1, golden_ratio],
            [0, 1, golden_ratio],
            [0, -1, -golden_ratio],
            [0, 1, -golden_ratio],
            [golden_ratio, 0, -1],
            [golden_ratio, 0, 1],
            [-golden_ratio, 0, -1],
            [-golden_ratio, 0, 1],
        ],
        dtype=float,
    )
    vertices *= radius_um / np.linalg.norm(vertices[0])
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=int,
    )

    for _level in range(refinement):
        midpoint_indices: dict[tuple[int, int], int] = {}
        new_vertices = list(vertices)

        def midpoint_index(first: int, second: int) -> int:
            edge = (min(first, second), max(first, second))
            if edge in midpoint_indices:
                return midpoint_indices[edge]
            midpoint = 0.5 * (vertices[first] + vertices[second])
            midpoint *= radius_um / np.linalg.norm(midpoint)
            index = len(new_vertices)
            new_vertices.append(midpoint)
            midpoint_indices[edge] = index
            return index

        new_faces: list[list[int]] = []
        for first, second, third in faces:
            midpoint_01 = midpoint_index(first, second)
            midpoint_12 = midpoint_index(second, third)
            midpoint_20 = midpoint_index(third, first)
            new_faces.extend(
                [
                    [first, midpoint_01, midpoint_20],
                    [midpoint_01, second, midpoint_12],
                    [midpoint_20, midpoint_12, third],
                    [midpoint_01, midpoint_12, midpoint_20],
                ]
            )
        vertices = np.asarray(new_vertices, dtype=float)
        faces = np.asarray(new_faces, dtype=int)

    return vertices, faces


def extract_edges(faces: np.ndarray) -> np.ndarray:
    """Return unique undirected mesh edges."""

    all_edges = np.vstack(
        (
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        )
    )
    all_edges.sort(axis=1)
    return np.unique(all_edges, axis=0)


def triangle_areas_and_gradients(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return triangle areas and their gradients with respect to each vertex."""

    first = positions_um[faces[:, 0]]
    second = positions_um[faces[:, 1]]
    third = positions_um[faces[:, 2]]
    cross_product = np.cross(second - first, third - first)
    cross_norm = np.linalg.norm(cross_product, axis=1)
    normal = cross_product / np.maximum(cross_norm[:, np.newaxis], 1.0e-15)
    areas = 0.5 * cross_norm
    gradient_first = 0.5 * np.cross(second - third, normal)
    gradient_second = 0.5 * np.cross(third - first, normal)
    gradient_third = 0.5 * np.cross(first - second, normal)
    return areas, gradient_first, gradient_second, gradient_third


def enclosed_volume_and_gradient(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return the oriented enclosed volume and its vertex gradient."""

    first_indices = faces[:, 0]
    second_indices = faces[:, 1]
    third_indices = faces[:, 2]
    first = positions_um[first_indices]
    second = positions_um[second_indices]
    third = positions_um[third_indices]
    volume = float(
        np.sum(first * np.cross(second, third)) / 6.0
    )
    gradient = np.zeros_like(positions_um)
    np.add.at(
        gradient,
        first_indices,
        np.cross(second, third) / 6.0,
    )
    np.add.at(
        gradient,
        second_indices,
        np.cross(third, first) / 6.0,
    )
    np.add.at(
        gradient,
        third_indices,
        np.cross(first, second) / 6.0,
    )
    return volume, gradient


def enclosed_volume_centroid_and_gradients(
    positions_um: np.ndarray,
    faces: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return volume, volume centroid, and both analytical gradients.

    The closed triangular surface is decomposed into oriented tetrahedra
    sharing the origin.  ``centroid_gradient[v, j, k]`` is the derivative
    of centroid component ``j`` with respect to coordinate ``k`` of vertex
    ``v``.
    """

    first_indices = faces[:, 0]
    second_indices = faces[:, 1]
    third_indices = faces[:, 2]
    first = positions_um[first_indices]
    second = positions_um[second_indices]
    third = positions_um[third_indices]
    tetrahedral_volume = (
        np.sum(first * np.cross(second, third), axis=1) / 6.0
    )
    volume = float(np.sum(tetrahedral_volume))
    if volume <= 1.0e-12:
        raise ValueError("closed surface must have positive enclosed volume")

    vertex_sum = first + second + third
    first_moment = np.sum(
        tetrahedral_volume[:, np.newaxis] * vertex_sum / 4.0,
        axis=0,
    )
    centroid = first_moment / volume

    local_volume_gradients = (
        np.cross(second, third) / 6.0,
        np.cross(third, first) / 6.0,
        np.cross(first, second) / 6.0,
    )
    volume_gradient = np.zeros_like(positions_um)
    centroid_gradient = np.zeros(
        (len(positions_um), 3, 3),
        dtype=float,
    )
    identity = np.eye(3)[np.newaxis, :, :]
    moment_offset = vertex_sum / 4.0 - centroid[np.newaxis, :]
    for vertex_indices, local_volume_gradient in zip(
        (first_indices, second_indices, third_indices),
        local_volume_gradients,
    ):
        np.add.at(
            volume_gradient,
            vertex_indices,
            local_volume_gradient,
        )
        local_centroid_gradient = (
            np.einsum(
                "fi,fj->fij",
                moment_offset,
                local_volume_gradient,
            )
            + tetrahedral_volume[:, np.newaxis, np.newaxis]
            * identity
            / 4.0
        ) / volume
        np.add.at(
            centroid_gradient,
            vertex_indices,
            local_centroid_gradient,
        )
    return volume, centroid, volume_gradient, centroid_gradient


class QuasiStaticCellShellModel:
    """Triangulated quasi-static cell shell driven through a rounded pore."""

    def __init__(
        self,
        parameters: CellShellParameters,
        aperture: RoundedAperture,
    ) -> None:
        self.parameters = parameters
        self.aperture = aperture
        radius_um = 0.5 * parameters.cell_diameter_um
        self.reference_positions_um, self.faces = make_icosphere(
            radius_um,
            parameters.mesh_refinement,
        )
        self.edges = extract_edges(self.faces)
        (
            self.reference_face_areas_um2,
            _gradient_first,
            _gradient_second,
            _gradient_third,
        ) = triangle_areas_and_gradients(
            self.reference_positions_um,
            self.faces,
        )
        self.reference_vertex_areas_um2 = np.zeros(
            len(self.reference_positions_um)
        )
        for local_vertex in range(3):
            np.add.at(
                self.reference_vertex_areas_um2,
                self.faces[:, local_vertex],
                self.reference_face_areas_um2 / 3.0,
            )
        (
            self.reference_volume_um3,
            _volume_gradient,
        ) = enclosed_volume_and_gradient(
            self.reference_positions_um,
            self.faces,
        )
        edge_vectors = (
            self.reference_positions_um[self.edges[:, 1]]
            - self.reference_positions_um[self.edges[:, 0]]
        )
        self.reference_edge_lengths_um = np.linalg.norm(
            edge_vectors,
            axis=1,
        )
        if self.reference_volume_um3 <= 0.0:
            raise ValueError("reference mesh must have positive volume")

    @property
    def vertex_count(self) -> int:
        return len(self.reference_positions_um)

    def initial_state(self, center_x_um: float) -> np.ndarray:
        """Return a translated spherical reference state as a flat vector."""

        positions = self.reference_positions_um.copy()
        positions[:, 0] += center_x_um
        return positions.ravel()

    def _surface_response(
        self,
        area_ratio: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return regularized energy density and tension for all triangles."""

        parameters = self.parameters
        lower_ratio = 0.05
        upper_ratio = parameters.maximum_area_ratio - 0.02
        clipped_ratio = np.clip(
            area_ratio,
            lower_ratio,
            upper_ratio,
        )
        energy_density = surface_energy_density(
            clipped_ratio,
            parameters.initial_cortical_tension_n_per_um,
            parameters.maximum_area_ratio,
        )
        tension = cortical_tension(
            clipped_ratio,
            parameters.initial_cortical_tension_n_per_um,
            parameters.maximum_area_ratio,
        )

        below = area_ratio < lower_ratio
        above = area_ratio > upper_ratio
        for mask, boundary_ratio in (
            (below, lower_ratio),
            (above, upper_ratio),
        ):
            if not np.any(mask):
                continue
            boundary_energy = float(
                surface_energy_density(
                    boundary_ratio,
                    parameters.initial_cortical_tension_n_per_um,
                    parameters.maximum_area_ratio,
                )
            )
            boundary_tension = float(
                cortical_tension(
                    boundary_ratio,
                    parameters.initial_cortical_tension_n_per_um,
                    parameters.maximum_area_ratio,
                )
            )
            offset = area_ratio[mask] - boundary_ratio
            energy_density[mask] = (
                boundary_energy
                + boundary_tension * offset
                + 0.5
                * parameters.constitutive_barrier_n_per_um
                * offset**2
            )
            tension[mask] = (
                boundary_tension
                + parameters.constitutive_barrier_n_per_um * offset
            )
        return energy_density, tension

    def energy_and_gradient(
        self,
        state: np.ndarray,
        *,
        target_x_um: float,
    ) -> tuple[float, np.ndarray]:
        """Return total quasi-static energy and its analytical gradient."""

        parameters = self.parameters
        positions = np.asarray(state, dtype=float).reshape(
            self.vertex_count,
            3,
        )
        gradient = np.zeros_like(positions)
        total_energy = 0.0

        (
            face_areas,
            gradient_first,
            gradient_second,
            gradient_third,
        ) = triangle_areas_and_gradients(positions, self.faces)
        area_ratio = face_areas / self.reference_face_areas_um2
        energy_density, face_tension = self._surface_response(area_ratio)
        total_energy += float(
            np.sum(self.reference_face_areas_um2 * energy_density)
        )
        np.add.at(
            gradient,
            self.faces[:, 0],
            face_tension[:, np.newaxis] * gradient_first,
        )
        np.add.at(
            gradient,
            self.faces[:, 1],
            face_tension[:, np.newaxis] * gradient_second,
        )
        np.add.at(
            gradient,
            self.faces[:, 2],
            face_tension[:, np.newaxis] * gradient_third,
        )

        (
            current_volume,
            volume_centroid,
            volume_gradient,
            volume_centroid_gradient,
        ) = enclosed_volume_centroid_and_gradients(
            positions,
            self.faces,
        )
        volume_ratio = current_volume / self.reference_volume_um3
        volume_error = volume_ratio - 1.0
        total_energy += (
            0.5
            * parameters.volume_stiffness_n_per_um2
            * self.reference_volume_um3
            * volume_error**2
        )
        gradient += (
            parameters.volume_stiffness_n_per_um2
            * volume_error
            * volume_gradient
        )

        first_indices = self.edges[:, 0]
        second_indices = self.edges[:, 1]
        edge_vectors = (
            positions[second_indices] - positions[first_indices]
        )
        edge_lengths = np.linalg.norm(edge_vectors, axis=1)
        edge_extension = edge_lengths - self.reference_edge_lengths_um
        total_energy += float(
            0.5
            * parameters.mesh_edge_stiffness_n_per_um
            * np.sum(edge_extension**2)
        )
        edge_force = (
            parameters.mesh_edge_stiffness_n_per_um
            * edge_extension[:, np.newaxis]
            * edge_vectors
            / np.maximum(edge_lengths[:, np.newaxis], 1.0e-15)
        )
        np.add.at(gradient, second_indices, edge_force)
        np.add.at(gradient, first_indices, -edge_force)

        face_centroids = (
            positions[self.faces[:, 0]]
            + positions[self.faces[:, 1]]
            + positions[self.faces[:, 2]]
        ) / 3.0
        penetration, penetration_gradient = (
            self.aperture.penetration_and_gradient(face_centroids)
        )
        scaled_penetration = (
            penetration / parameters.contact_smoothing_um
        )
        smooth_penetration = (
            parameters.contact_smoothing_um
            * np.logaddexp(0.0, scaled_penetration)
        )
        contact_derivative = (
            parameters.contact_stiffness_n_per_um3
            * (0.5 * self.reference_face_areas_um2)
            * smooth_penetration
            * expit(scaled_penetration)
        )
        total_energy += float(
            0.5
            * parameters.contact_stiffness_n_per_um3
            * np.sum(
                0.5
                * self.reference_face_areas_um2
                * smooth_penetration**2
            )
        )
        contact_gradient = (
            contact_derivative[:, np.newaxis]
            * penetration_gradient
            / 3.0
        )
        for local_vertex in range(3):
            np.add.at(
                gradient,
                self.faces[:, local_vertex],
                contact_gradient,
            )

        vertex_penetration, vertex_penetration_gradient = (
            self.aperture.penetration_and_gradient(positions)
        )
        scaled_vertex_penetration = (
            vertex_penetration / parameters.contact_smoothing_um
        )
        smooth_vertex_penetration = (
            parameters.contact_smoothing_um
            * np.logaddexp(0.0, scaled_vertex_penetration)
        )
        vertex_contact_derivative = (
            parameters.contact_stiffness_n_per_um3
            * (0.5 * self.reference_vertex_areas_um2)
            * smooth_vertex_penetration
            * expit(scaled_vertex_penetration)
        )
        total_energy += float(
            0.5
            * parameters.contact_stiffness_n_per_um3
            * np.sum(
                0.5
                * self.reference_vertex_areas_um2
                * smooth_vertex_penetration**2
            )
        )
        gradient += (
            vertex_contact_derivative[:, np.newaxis]
            * vertex_penetration_gradient
        )

        centroid_offset = volume_centroid.copy()
        centroid_offset[0] -= target_x_um
        total_energy += (
            0.5
            * parameters.axial_control_stiffness_n_per_um
            * centroid_offset[0] ** 2
            + 0.5
            * parameters.transverse_control_stiffness_n_per_um
            * np.sum(centroid_offset[1:] ** 2)
        )
        centroid_control_derivative = np.array(
            [
                parameters.axial_control_stiffness_n_per_um
                * centroid_offset[0],
                parameters.transverse_control_stiffness_n_per_um
                * centroid_offset[1],
                parameters.transverse_control_stiffness_n_per_um
                * centroid_offset[2],
            ]
        )
        gradient += np.einsum(
            "voi,o->vi",
            volume_centroid_gradient,
            centroid_control_derivative,
        )

        return total_energy, gradient.ravel()

    def solve(
        self,
        *,
        target_x_um: float,
        initial_state: np.ndarray | None = None,
        max_iterations: int = 1600,
    ) -> CellShellSolution:
        """Minimize the quasi-static energy at one controlled axial position."""

        if initial_state is None:
            state0 = self.initial_state(target_x_um)
        else:
            state0 = np.asarray(initial_state, dtype=float).copy()
        result = minimize(
            lambda state: self.energy_and_gradient(
                state,
                target_x_um=target_x_um,
            ),
            state0,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": max_iterations,
                "maxfun": max_iterations * 80,
                "maxcor": 30,
                "ftol": 1.0e-13,
                "gtol": 1.0e-7,
            },
        )
        return self.summarize_solution(
            result.x,
            target_x_um=target_x_um,
            converged=bool(result.success),
            iterations=int(result.nit),
        )

    def solve_transit(
        self,
        target_positions_um: list[float] | np.ndarray,
        *,
        max_iterations: int = 1600,
    ) -> list[CellShellSolution]:
        """Solve a sequence of positions using the previous state as continuation."""

        targets = np.asarray(target_positions_um, dtype=float)
        if targets.ndim != 1 or len(targets) == 0:
            raise ValueError("target_positions_um must be a non-empty 1D sequence")
        solutions: list[CellShellSolution] = []
        state: np.ndarray | None = None
        for target in targets:
            solution = self.solve(
                target_x_um=float(target),
                initial_state=state,
                max_iterations=max_iterations,
            )
            solutions.append(solution)
            state = solution.positions_um.ravel()
        return solutions

    def summarize_solution(
        self,
        state: np.ndarray,
        *,
        target_x_um: float,
        converged: bool,
        iterations: int,
    ) -> CellShellSolution:
        """Convert an optimized state into physical observables."""

        positions = np.asarray(state, dtype=float).reshape(
            self.vertex_count,
            3,
        )
        face_areas = triangle_areas_and_gradients(
            positions,
            self.faces,
        )[0]
        area_ratio = face_areas / self.reference_face_areas_um2
        _energy_density, face_tension = self._surface_response(area_ratio)
        tensile_face_tension = np.maximum(face_tension, 0.0)

        vertex_tension_sum = np.zeros(self.vertex_count)
        vertex_area_sum = np.zeros(self.vertex_count)
        for local_vertex in range(3):
            np.add.at(
                vertex_tension_sum,
                self.faces[:, local_vertex],
                tensile_face_tension * self.reference_face_areas_um2,
            )
            np.add.at(
                vertex_area_sum,
                self.faces[:, local_vertex],
                self.reference_face_areas_um2,
            )
        vertex_tension = (
            vertex_tension_sum / np.maximum(vertex_area_sum, 1.0e-15)
        )
        piezo_probability = piezo1_open_probability(
            vertex_tension,
            half_activation_tension_n_per_um=(
                self.parameters
                .piezo1_half_activation_tension_n_per_um
            ),
            slope_n_per_um=(
                self.parameters.piezo1_activation_slope_n_per_um
            ),
        )

        (
            volume,
            volume_centroid,
            _volume_gradient,
            _volume_centroid_gradient,
        ) = enclosed_volume_centroid_and_gradients(
            positions,
            self.faces,
        )
        volume_error = volume / self.reference_volume_um3 - 1.0
        internal_pressure = (
            -self.parameters.volume_stiffness_n_per_um2 * volume_error
        )
        reaction_force = (
            self.parameters.axial_control_stiffness_n_per_um
            * (target_x_um - volume_centroid[0])
        )
        face_centroids = (
            positions[self.faces[:, 0]]
            + positions[self.faces[:, 1]]
            + positions[self.faces[:, 2]]
        ) / 3.0
        penetration = self.aperture.penetration_and_gradient(
            face_centroids
        )[0]
        vertex_penetration = self.aperture.penetration_and_gradient(
            positions
        )[0]
        total_energy, total_gradient = self.energy_and_gradient(
            state,
            target_x_um=target_x_um,
        )
        return CellShellSolution(
            target_x_um=float(target_x_um),
            positions_um=positions.copy(),
            faces=self.faces.copy(),
            face_area_ratio=area_ratio,
            face_tension_n_per_um=tensile_face_tension,
            vertex_tension_n_per_um=vertex_tension,
            vertex_piezo1_open_probability=piezo_probability,
            volume_um3=float(volume),
            volume_error_fraction=float(volume_error),
            internal_pressure_n_per_um2=float(internal_pressure),
            axial_reaction_force_n=float(reaction_force),
            maximum_contact_penetration_um=float(
                max(
                    np.max(penetration),
                    np.max(vertex_penetration),
                    0.0,
                )
            ),
            total_energy_n_um=float(total_energy),
            converged=converged,
            iterations=iterations,
            gradient_inf_norm_n=float(
                np.max(np.abs(total_gradient))
            ),
        )


@dataclass(frozen=True)
class AxisymmetricCellShellParameters:
    """Parameters for the stable axisymmetric v8 aperture benchmark."""

    cell_diameter_um: float = 8.5
    initial_cortical_tension_n_per_um: float = 0.035
    maximum_area_ratio: float = 2.0
    volume_stiffness_n_per_um2: float = 1000.0
    contact_stiffness_n_per_um3: float = 2000.0
    contact_smoothing_um: float = 0.02
    axial_control_stiffness_n_per_um: float = 100.0
    meridional_edge_stiffness_n_per_um: float = 0.02
    constitutive_barrier_n_per_um: float = 20.0
    piezo1_half_activation_tension_n_per_um: float = 1.4
    piezo1_activation_slope_n_per_um: float = 0.7
    profile_node_count: int = 41
    azimuthal_node_count: int = 32


class AxisymmetricQuasiStaticCellShellModel:
    """Surface-of-revolution benchmark for a cell crossing a circular pore.

    This parameterization removes tangential mesh-collapse modes from the
    straight-pore benchmark while retaining the published area-tension law,
    volume reaction, rounded rigid contact, and a controlled volume centroid.
    A later curved-channel extension must return to a general 3D shell and use
    this axisymmetric solution as its morphology benchmark.
    """

    def __init__(
        self,
        parameters: AxisymmetricCellShellParameters,
        aperture: RoundedAperture,
    ) -> None:
        if parameters.profile_node_count < 9:
            raise ValueError("profile_node_count must be at least 9")
        if parameters.azimuthal_node_count < 12:
            raise ValueError("azimuthal_node_count must be at least 12")
        self.parameters = parameters
        self.aperture = aperture
        self.profile_coordinate = np.linspace(
            -1.0,
            1.0,
            parameters.profile_node_count,
        )
        radius = 0.5 * parameters.cell_diameter_um
        self.reference_half_length_um = radius
        self.reference_radii_um = (
            radius
            * np.sqrt(
                np.maximum(
                    1.0 - self.profile_coordinate**2,
                    0.0,
                )
            )
        )
        (
            self.reference_segment_areas_um2,
            self.reference_volume_um3,
            _reference_centroid,
            _reference_edge_lengths,
        ) = self._profile_observables(
            center_x_um=0.0,
            half_length_um=radius,
            radii_um=self.reference_radii_um,
        )
        self.reference_edge_lengths_um = _reference_edge_lengths
        self.reference_contact_node_areas_um2 = np.zeros(
            parameters.profile_node_count
        )
        self.reference_contact_node_areas_um2[:-1] += (
            self.reference_segment_areas_um2 / 2.0
        )
        self.reference_contact_node_areas_um2[1:] += (
            self.reference_segment_areas_um2 / 2.0
        )

    @property
    def variable_count(self) -> int:
        return self.parameters.profile_node_count

    def initial_state(self, center_x_um: float) -> np.ndarray:
        """Return center, half-length, and internal profile radii."""

        return np.concatenate(
            (
                np.array(
                    [center_x_um, self.reference_half_length_um]
                ),
                self.reference_radii_um[1:-1],
            )
        )

    def _unpack_state(
        self,
        state: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        variables = np.asarray(state, dtype=float)
        if variables.shape != (self.variable_count,):
            raise ValueError(
                f"state must have shape ({self.variable_count},)"
            )
        radii = np.zeros(self.parameters.profile_node_count)
        radii[1:-1] = variables[2:]
        return float(variables[0]), float(variables[1]), radii

    def _surface_response(
        self,
        area_ratio: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        parameters = self.parameters
        lower_ratio = 0.05
        upper_ratio = parameters.maximum_area_ratio - 0.02
        clipped_ratio = np.clip(
            area_ratio,
            lower_ratio,
            upper_ratio,
        )
        energy_density = surface_energy_density(
            clipped_ratio,
            parameters.initial_cortical_tension_n_per_um,
            parameters.maximum_area_ratio,
        )
        tension = cortical_tension(
            clipped_ratio,
            parameters.initial_cortical_tension_n_per_um,
            parameters.maximum_area_ratio,
        )
        for mask, boundary_ratio in (
            (area_ratio < lower_ratio, lower_ratio),
            (area_ratio > upper_ratio, upper_ratio),
        ):
            if not np.any(mask):
                continue
            boundary_energy = float(
                surface_energy_density(
                    boundary_ratio,
                    parameters.initial_cortical_tension_n_per_um,
                    parameters.maximum_area_ratio,
                )
            )
            boundary_tension = float(
                cortical_tension(
                    boundary_ratio,
                    parameters.initial_cortical_tension_n_per_um,
                    parameters.maximum_area_ratio,
                )
            )
            offset = area_ratio[mask] - boundary_ratio
            energy_density[mask] = (
                boundary_energy
                + boundary_tension * offset
                + 0.5
                * parameters.constitutive_barrier_n_per_um
                * offset**2
            )
            tension[mask] = (
                boundary_tension
                + parameters.constitutive_barrier_n_per_um * offset
            )
        return energy_density, tension

    def _profile_observables(
        self,
        *,
        center_x_um: float,
        half_length_um: float,
        radii_um: np.ndarray,
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        coordinate = self.profile_coordinate
        coordinate_step = np.diff(coordinate)
        axial_step = half_length_um * coordinate_step
        radial_step = np.diff(radii_um)
        edge_lengths = np.sqrt(axial_step**2 + radial_step**2)
        segment_areas = (
            np.pi
            * (radii_um[:-1] + radii_um[1:])
            * edge_lengths
        )

        gauss_coordinate = np.array(
            [
                0.5 * (1.0 - np.sqrt(3.0 / 5.0)),
                0.5,
                0.5 * (1.0 + np.sqrt(3.0 / 5.0)),
            ]
        )
        gauss_weight = np.array([5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0])
        interpolation = gauss_coordinate[np.newaxis, :]
        radius_at_gauss = (
            radii_um[:-1, np.newaxis] * (1.0 - interpolation)
            + radii_um[1:, np.newaxis] * interpolation
        )
        coordinate_at_gauss = (
            coordinate[:-1, np.newaxis] * (1.0 - interpolation)
            + coordinate[1:, np.newaxis] * interpolation
        )
        integral_radius_squared = float(
            np.sum(
                coordinate_step[:, np.newaxis]
                * gauss_weight[np.newaxis, :]
                * radius_at_gauss**2
            )
        )
        integral_coordinate_radius_squared = float(
            np.sum(
                coordinate_step[:, np.newaxis]
                * gauss_weight[np.newaxis, :]
                * coordinate_at_gauss
                * radius_at_gauss**2
            )
        )
        volume = (
            np.pi * half_length_um * integral_radius_squared
        )
        centroid = (
            center_x_um
            + half_length_um
            * integral_coordinate_radius_squared
            / max(integral_radius_squared, 1.0e-15)
        )
        return segment_areas, float(volume), float(centroid), edge_lengths

    def _profile_contact_penetration_and_gradient(
        self,
        points_um: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return contact for a single-valued axisymmetric radius profile.

        Within the plate slab, admissibility is expressed directly as
        ``radius <= rounded_bore_radius(x)``.  This supplies the radial
        descent direction that a Euclidean nearest-surface distance lacks at
        the exact mid-plane of a symmetric pore.
        """

        points = np.asarray(points_um, dtype=float)
        penetration, gradient = (
            self.aperture.penetration_and_gradient(points)
        )
        x_coordinate = points[:, 0]
        radial_coordinate = np.linalg.norm(points[:, 1:3], axis=1)
        absolute_x = np.abs(x_coordinate)
        half_thickness = 0.5 * self.aperture.plate_thickness_um
        inside_slab = absolute_x <= half_thickness
        if not np.any(inside_slab):
            return penetration, gradient

        edge_radius = self.aperture.edge_radius_um
        straight_half_length = half_thickness - edge_radius
        slab_absolute_x = absolute_x[inside_slab]
        rounded_offset = np.maximum(
            slab_absolute_x - straight_half_length,
            0.0,
        )
        rounded_root = np.sqrt(
            np.maximum(
                edge_radius**2 - rounded_offset**2,
                1.0e-14,
            )
        )
        allowed_radius = np.where(
            slab_absolute_x <= straight_half_length,
            self.aperture.pore_radius_um,
            (
                self.aperture.pore_radius_um
                + edge_radius
                - rounded_root
            ),
        )
        penetration[inside_slab] = (
            radial_coordinate[inside_slab] - allowed_radius
        )
        gradient[inside_slab] = 0.0
        rounded = (
            inside_slab
            & (absolute_x > straight_half_length)
        )
        if np.any(rounded):
            offset = (
                absolute_x[rounded] - straight_half_length
            )
            root = np.sqrt(
                np.maximum(edge_radius**2 - offset**2, 1.0e-14)
            )
            gradient[rounded, 0] = (
                -offset / root * np.sign(x_coordinate[rounded])
            )
        slab_indices = np.flatnonzero(inside_slab)
        radial_safe = np.maximum(
            radial_coordinate[inside_slab],
            1.0e-15,
        )
        gradient[slab_indices, 1:3] = (
            points[inside_slab, 1:3]
            / radial_safe[:, np.newaxis]
        )
        return penetration, gradient

    def energy_and_gradient(
        self,
        state: np.ndarray,
        *,
        target_x_um: float,
    ) -> tuple[float, np.ndarray]:
        """Return axisymmetric energy and its analytical gradient."""

        parameters = self.parameters
        center, half_length, radii = self._unpack_state(state)
        coordinate = self.profile_coordinate
        coordinate_step = np.diff(coordinate)
        axial_step = half_length * coordinate_step
        radial_step = np.diff(radii)
        edge_length = np.sqrt(axial_step**2 + radial_step**2)
        radius_sum = radii[:-1] + radii[1:]
        segment_area = np.pi * radius_sum * edge_length
        area_ratio = segment_area / self.reference_segment_areas_um2
        energy_density, tension = self._surface_response(area_ratio)
        total_energy = float(
            np.sum(
                self.reference_segment_areas_um2 * energy_density
            )
        )
        gradient = np.zeros(self.variable_count)
        area_half_length_derivative = (
            np.pi
            * radius_sum
            * axial_step
            / np.maximum(edge_length, 1.0e-15)
            * coordinate_step
        )
        area_left_radius_derivative = np.pi * (
            edge_length
            - radius_sum
            * radial_step
            / np.maximum(edge_length, 1.0e-15)
        )
        area_right_radius_derivative = np.pi * (
            edge_length
            + radius_sum
            * radial_step
            / np.maximum(edge_length, 1.0e-15)
        )
        gradient[1] += float(
            np.sum(tension * area_half_length_derivative)
        )
        radius_gradient = np.zeros_like(radii)
        radius_gradient[:-1] += (
            tension * area_left_radius_derivative
        )
        radius_gradient[1:] += (
            tension * area_right_radius_derivative
        )

        gauss_coordinate = np.array(
            [
                0.5 * (1.0 - np.sqrt(3.0 / 5.0)),
                0.5,
                0.5 * (1.0 + np.sqrt(3.0 / 5.0)),
            ]
        )
        gauss_weight = np.array([5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0])
        interpolation = gauss_coordinate[np.newaxis, :]
        left_basis = 1.0 - interpolation
        right_basis = interpolation
        radius_at_gauss = (
            radii[:-1, np.newaxis] * left_basis
            + radii[1:, np.newaxis] * right_basis
        )
        coordinate_at_gauss = (
            coordinate[:-1, np.newaxis] * left_basis
            + coordinate[1:, np.newaxis] * right_basis
        )
        integration_weight = (
            coordinate_step[:, np.newaxis]
            * gauss_weight[np.newaxis, :]
        )
        integral_radius_squared = float(
            np.sum(integration_weight * radius_at_gauss**2)
        )
        integral_coordinate_radius_squared = float(
            np.sum(
                integration_weight
                * coordinate_at_gauss
                * radius_at_gauss**2
            )
        )
        integral_radius_derivative = np.zeros_like(radii)
        coordinate_integral_radius_derivative = np.zeros_like(radii)
        left_integral_derivative = np.sum(
            integration_weight
            * 2.0
            * radius_at_gauss
            * left_basis,
            axis=1,
        )
        right_integral_derivative = np.sum(
            integration_weight
            * 2.0
            * radius_at_gauss
            * right_basis,
            axis=1,
        )
        left_coordinate_integral_derivative = np.sum(
            integration_weight
            * coordinate_at_gauss
            * 2.0
            * radius_at_gauss
            * left_basis,
            axis=1,
        )
        right_coordinate_integral_derivative = np.sum(
            integration_weight
            * coordinate_at_gauss
            * 2.0
            * radius_at_gauss
            * right_basis,
            axis=1,
        )
        integral_radius_derivative[:-1] += (
            left_integral_derivative
        )
        integral_radius_derivative[1:] += (
            right_integral_derivative
        )
        coordinate_integral_radius_derivative[:-1] += (
            left_coordinate_integral_derivative
        )
        coordinate_integral_radius_derivative[1:] += (
            right_coordinate_integral_derivative
        )
        volume = (
            np.pi * half_length * integral_radius_squared
        )
        volume_derivative_half_length = (
            np.pi * integral_radius_squared
        )
        volume_derivative_radius = (
            np.pi * half_length * integral_radius_derivative
        )
        volume_ratio = volume / self.reference_volume_um3
        volume_error = volume_ratio - 1.0
        total_energy += (
            0.5
            * parameters.volume_stiffness_n_per_um2
            * self.reference_volume_um3
            * volume_error**2
        )
        volume_energy_derivative = (
            parameters.volume_stiffness_n_per_um2
            * volume_error
        )
        gradient[1] += (
            volume_energy_derivative
            * volume_derivative_half_length
        )
        radius_gradient += (
            volume_energy_derivative * volume_derivative_radius
        )

        normalized_profile_centroid = (
            integral_coordinate_radius_squared
            / max(integral_radius_squared, 1.0e-15)
        )
        volume_centroid = (
            center + half_length * normalized_profile_centroid
        )
        centroid_radius_derivative = (
            half_length
            * (
                coordinate_integral_radius_derivative
                * integral_radius_squared
                - integral_coordinate_radius_squared
                * integral_radius_derivative
            )
            / max(integral_radius_squared**2, 1.0e-15)
        )
        centroid_offset = volume_centroid - target_x_um
        total_energy += (
            0.5
            * parameters.axial_control_stiffness_n_per_um
            * centroid_offset**2
        )
        centroid_energy_derivative = (
            parameters.axial_control_stiffness_n_per_um
            * centroid_offset
        )
        gradient[0] += centroid_energy_derivative
        gradient[1] += (
            centroid_energy_derivative
            * normalized_profile_centroid
        )
        radius_gradient += (
            centroid_energy_derivative
            * centroid_radius_derivative
        )

        edge_extension = (
            edge_length - self.reference_edge_lengths_um
        )
        total_energy += float(
            0.5
            * parameters.meridional_edge_stiffness_n_per_um
            * np.sum(edge_extension**2)
        )
        edge_derivative = (
            parameters.meridional_edge_stiffness_n_per_um
            * edge_extension
        )
        gradient[1] += float(
            np.sum(
                edge_derivative
                * axial_step
                / np.maximum(edge_length, 1.0e-15)
                * coordinate_step
            )
        )
        radius_gradient[:-1] += (
            edge_derivative
            * (-radial_step)
            / np.maximum(edge_length, 1.0e-15)
        )
        radius_gradient[1:] += (
            edge_derivative
            * radial_step
            / np.maximum(edge_length, 1.0e-15)
        )

        node_x = center + half_length * coordinate
        node_points = np.column_stack(
            (node_x, radii, np.zeros_like(radii))
        )
        midpoint_coordinate = 0.5 * (
            coordinate[:-1] + coordinate[1:]
        )
        midpoint_radius = 0.5 * (
            radii[:-1] + radii[1:]
        )
        midpoint_points = np.column_stack(
            (
                center + half_length * midpoint_coordinate,
                midpoint_radius,
                np.zeros_like(midpoint_radius),
            )
        )
        for (
            points,
            reference_area,
            sample_coordinate,
            radius_left_weight,
            radius_right_weight,
        ) in (
            (
                node_points,
                0.5 * self.reference_contact_node_areas_um2,
                coordinate,
                np.ones(len(radii)),
                None,
            ),
            (
                midpoint_points,
                0.5 * self.reference_segment_areas_um2,
                midpoint_coordinate,
                np.full(len(midpoint_radius), 0.5),
                np.full(len(midpoint_radius), 0.5),
            ),
        ):
            penetration, penetration_gradient = (
                self._profile_contact_penetration_and_gradient(points)
            )
            scaled_penetration = (
                penetration / parameters.contact_smoothing_um
            )
            smooth_penetration = (
                parameters.contact_smoothing_um
                * np.logaddexp(0.0, scaled_penetration)
            )
            contact_scalar_derivative = (
                parameters.contact_stiffness_n_per_um3
                * reference_area
                * smooth_penetration
                * expit(scaled_penetration)
            )
            total_energy += float(
                0.5
                * parameters.contact_stiffness_n_per_um3
                * np.sum(
                    reference_area * smooth_penetration**2
                )
            )
            point_force = (
                contact_scalar_derivative[:, np.newaxis]
                * penetration_gradient
            )
            gradient[0] += float(np.sum(point_force[:, 0]))
            gradient[1] += float(
                np.sum(point_force[:, 0] * sample_coordinate)
            )
            if radius_right_weight is None:
                radius_gradient += (
                    point_force[:, 1] * radius_left_weight
                )
            else:
                radius_gradient[:-1] += (
                    point_force[:, 1] * radius_left_weight
                )
                radius_gradient[1:] += (
                    point_force[:, 1] * radius_right_weight
                )

        gradient[2:] += radius_gradient[1:-1]
        return total_energy, gradient

    def _triangulate_profile(
        self,
        *,
        center_x_um: float,
        half_length_um: float,
        radii_um: np.ndarray,
        segment_area_ratio: np.ndarray,
        segment_tension: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Revolve the meridional profile into a display/analysis mesh."""

        azimuth_count = self.parameters.azimuthal_node_count
        azimuth = np.linspace(
            0.0,
            2.0 * np.pi,
            azimuth_count,
            endpoint=False,
        )
        node_x = (
            center_x_um
            + half_length_um * self.profile_coordinate
        )
        vertices: list[list[float]] = [
            [float(node_x[0]), 0.0, 0.0]
        ]
        ring_indices: list[np.ndarray] = []
        for profile_index in range(1, len(radii_um) - 1):
            start_index = len(vertices)
            ring_indices.append(
                np.arange(
                    start_index,
                    start_index + azimuth_count,
                    dtype=int,
                )
            )
            vertices.extend(
                [
                    [
                        float(node_x[profile_index]),
                        float(
                            radii_um[profile_index]
                            * np.cos(phi)
                        ),
                        float(
                            radii_um[profile_index]
                            * np.sin(phi)
                        ),
                    ]
                    for phi in azimuth
                ]
            )
        right_tip_index = len(vertices)
        vertices.append([float(node_x[-1]), 0.0, 0.0])

        faces: list[list[int]] = []
        face_ratio: list[float] = []
        face_tension: list[float] = []
        first_ring = ring_indices[0]
        for azimuth_index in range(azimuth_count):
            next_index = (azimuth_index + 1) % azimuth_count
            faces.append(
                [
                    0,
                    int(first_ring[next_index]),
                    int(first_ring[azimuth_index]),
                ]
            )
            face_ratio.append(float(segment_area_ratio[0]))
            face_tension.append(float(segment_tension[0]))

        for profile_index in range(len(ring_indices) - 1):
            left_ring = ring_indices[profile_index]
            right_ring = ring_indices[profile_index + 1]
            segment_index = profile_index + 1
            for azimuth_index in range(azimuth_count):
                next_index = (azimuth_index + 1) % azimuth_count
                faces.extend(
                    [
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
                    ]
                )
                face_ratio.extend(
                    [
                        float(segment_area_ratio[segment_index]),
                        float(segment_area_ratio[segment_index]),
                    ]
                )
                face_tension.extend(
                    [
                        float(segment_tension[segment_index]),
                        float(segment_tension[segment_index]),
                    ]
                )

        last_ring = ring_indices[-1]
        last_segment_index = len(segment_area_ratio) - 1
        for azimuth_index in range(azimuth_count):
            next_index = (azimuth_index + 1) % azimuth_count
            faces.append(
                [
                    int(last_ring[azimuth_index]),
                    int(last_ring[next_index]),
                    right_tip_index,
                ]
            )
            face_ratio.append(
                float(segment_area_ratio[last_segment_index])
            )
            face_tension.append(
                float(segment_tension[last_segment_index])
            )
        positions = np.asarray(vertices, dtype=float)
        face_array = np.asarray(faces, dtype=int)
        if enclosed_volume_and_gradient(
            positions,
            face_array,
        )[0] < 0.0:
            face_array = face_array[:, [0, 2, 1]]
        return (
            positions,
            face_array,
            np.asarray(face_ratio),
            np.asarray(face_tension),
        )

    def summarize_solution(
        self,
        state: np.ndarray,
        *,
        target_x_um: float,
        converged: bool,
        iterations: int,
    ) -> CellShellSolution:
        """Convert an optimized profile into a 3D mesh and observables."""

        center, half_length, radii = self._unpack_state(state)
        (
            segment_area,
            volume,
            volume_centroid,
            _edge_length,
        ) = self._profile_observables(
            center_x_um=center,
            half_length_um=half_length,
            radii_um=radii,
        )
        area_ratio = segment_area / self.reference_segment_areas_um2
        _energy_density, segment_tension = self._surface_response(
            area_ratio
        )
        segment_tension = np.maximum(segment_tension, 0.0)
        (
            positions,
            faces,
            face_area_ratio,
            face_tension,
        ) = self._triangulate_profile(
            center_x_um=center,
            half_length_um=half_length,
            radii_um=radii,
            segment_area_ratio=area_ratio,
            segment_tension=segment_tension,
        )
        vertex_tension_sum = np.zeros(len(positions))
        vertex_face_count = np.zeros(len(positions))
        for local_vertex in range(3):
            np.add.at(
                vertex_tension_sum,
                faces[:, local_vertex],
                face_tension,
            )
            np.add.at(
                vertex_face_count,
                faces[:, local_vertex],
                1.0,
            )
        vertex_tension = (
            vertex_tension_sum
            / np.maximum(vertex_face_count, 1.0)
        )
        piezo_probability = piezo1_open_probability(
            vertex_tension,
            half_activation_tension_n_per_um=(
                self.parameters
                .piezo1_half_activation_tension_n_per_um
            ),
            slope_n_per_um=(
                self.parameters.piezo1_activation_slope_n_per_um
            ),
        )
        face_centroids = (
            positions[faces[:, 0]]
            + positions[faces[:, 1]]
            + positions[faces[:, 2]]
        ) / 3.0
        face_penetration = self.aperture.penetration_and_gradient(
            face_centroids
        )[0]
        vertex_penetration = self.aperture.penetration_and_gradient(
            positions
        )[0]
        total_energy, total_gradient = self.energy_and_gradient(
            state,
            target_x_um=target_x_um,
        )
        volume_error = volume / self.reference_volume_um3 - 1.0
        return CellShellSolution(
            target_x_um=float(target_x_um),
            positions_um=positions,
            faces=faces,
            face_area_ratio=face_area_ratio,
            face_tension_n_per_um=face_tension,
            vertex_tension_n_per_um=vertex_tension,
            vertex_piezo1_open_probability=piezo_probability,
            volume_um3=float(volume),
            volume_error_fraction=float(volume_error),
            internal_pressure_n_per_um2=float(
                -self.parameters.volume_stiffness_n_per_um2
                * volume_error
            ),
            axial_reaction_force_n=float(
                self.parameters.axial_control_stiffness_n_per_um
                * (target_x_um - volume_centroid)
            ),
            maximum_contact_penetration_um=float(
                max(
                    np.max(face_penetration),
                    np.max(vertex_penetration),
                    0.0,
                )
            ),
            total_energy_n_um=float(total_energy),
            converged=converged,
            iterations=iterations,
            gradient_inf_norm_n=float(
                np.max(np.abs(total_gradient))
            ),
        )

    def solve(
        self,
        *,
        target_x_um: float,
        initial_state: np.ndarray | None = None,
        max_iterations: int = 1800,
    ) -> CellShellSolution:
        """Solve one axisymmetric controlled-centroid equilibrium."""

        state0 = (
            self.initial_state(target_x_um)
            if initial_state is None
            else np.asarray(initial_state, dtype=float).copy()
        )
        radius = 0.5 * self.parameters.cell_diameter_um
        bounds = [
            (None, None),
            (0.55 * radius, 3.5 * radius),
            *[
                (1.0e-4, 2.5 * radius)
                for _index in range(
                    self.parameters.profile_node_count - 2
                )
            ],
        ]
        result = minimize(
            lambda state: self.energy_and_gradient(
                state,
                target_x_um=target_x_um,
            ),
            state0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": max_iterations,
                "ftol": 1.0e-11,
            },
        )
        return self.summarize_solution(
            result.x,
            target_x_um=target_x_um,
            converged=bool(result.success),
            iterations=int(result.nit),
        )

    def solve_symmetric_transition(
        self,
        *,
        max_iterations: int = 2200,
    ) -> CellShellSolution:
        """Solve the centered reflection-symmetric transition state."""

        node_count = self.parameters.profile_node_count
        if node_count % 2 == 0:
            raise ValueError(
                "profile_node_count must be odd for a symmetric transition"
            )
        middle_index = node_count // 2
        full_state0 = self.initial_state(0.0)
        reduced_state0 = np.concatenate(
            (
                np.array([full_state0[1]]),
                full_state0[2 + middle_index - 1 :],
            )
        )

        def expand_state(reduced_state: np.ndarray) -> np.ndarray:
            radii = np.zeros(node_count)
            radii[middle_index : node_count - 1] = (
                reduced_state[1:]
            )
            radii[1:middle_index] = radii[
                -2:middle_index:-1
            ]
            return np.concatenate(
                (
                    np.array([0.0, reduced_state[0]]),
                    radii[1:-1],
                )
            )

        def reduced_energy_and_gradient(
            reduced_state: np.ndarray,
        ) -> tuple[float, np.ndarray]:
            full_state = expand_state(reduced_state)
            energy, full_gradient = self.energy_and_gradient(
                full_state,
                target_x_um=0.0,
            )
            reduced_gradient = np.zeros_like(reduced_state)
            reduced_gradient[0] = full_gradient[1]
            radius_gradient = full_gradient[2:]
            reduced_gradient[1] = radius_gradient[middle_index - 1]
            for profile_index in range(
                middle_index + 1,
                node_count - 1,
            ):
                reduced_index = 1 + profile_index - middle_index
                mirror_index = node_count - 1 - profile_index
                reduced_gradient[reduced_index] = (
                    radius_gradient[profile_index - 1]
                    + radius_gradient[mirror_index - 1]
                )
            return energy, reduced_gradient

        radius = 0.5 * self.parameters.cell_diameter_um
        bounds = [
            (0.55 * radius, 3.5 * radius),
            *[
                (1.0e-4, 2.5 * radius)
                for _index in range(len(reduced_state0) - 1)
            ],
        ]
        result = minimize(
            reduced_energy_and_gradient,
            reduced_state0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": max_iterations,
                "ftol": 1.0e-11,
            },
        )
        return self.summarize_solution(
            expand_state(result.x),
            target_x_um=0.0,
            converged=bool(result.success),
            iterations=int(result.nit),
        )

    def solve_transit(
        self,
        target_positions_um: list[float] | np.ndarray,
        *,
        max_iterations: int = 1800,
    ) -> list[CellShellSolution]:
        """Continue the stable axisymmetric profile through target positions."""

        targets = np.asarray(target_positions_um, dtype=float)
        if targets.ndim != 1 or len(targets) == 0:
            raise ValueError("target_positions_um must be a non-empty 1D sequence")
        state: np.ndarray | None = None
        solutions: list[CellShellSolution] = []
        for target in targets:
            solution = self.solve(
                target_x_um=float(target),
                initial_state=state,
                max_iterations=max_iterations,
            )
            solutions.append(solution)
            center_guess = float(
                solution.positions_um[:, 0].mean()
            )
            profile_radii = np.array(
                [
                    0.0,
                    *[
                        float(
                            np.linalg.norm(
                                solution.positions_um[
                                    1
                                    + ring_index
                                    * self.parameters
                                    .azimuthal_node_count,
                                    1:3,
                                ]
                            )
                        )
                        for ring_index in range(
                            self.parameters.profile_node_count - 2
                        )
                    ],
                    0.0,
                ]
            )
            axial_min = float(np.min(solution.positions_um[:, 0]))
            axial_max = float(np.max(solution.positions_um[:, 0]))
            state = np.concatenate(
                (
                    np.array(
                        [
                            center_guess,
                            0.5 * (axial_max - axial_min),
                        ]
                    ),
                    profile_radii[1:-1],
                )
            )
        return solutions


def mirror_solution_across_aperture(
    solution: CellShellSolution,
) -> CellShellSolution:
    """Return the mechanically mirrored exit-side equilibrium."""

    positions = solution.positions_um.copy()
    positions[:, 0] *= -1.0
    mirrored_faces = solution.faces[:, [0, 2, 1]].copy()
    return CellShellSolution(
        target_x_um=-solution.target_x_um,
        positions_um=positions,
        faces=mirrored_faces,
        face_area_ratio=solution.face_area_ratio.copy(),
        face_tension_n_per_um=(
            solution.face_tension_n_per_um.copy()
        ),
        vertex_tension_n_per_um=(
            solution.vertex_tension_n_per_um.copy()
        ),
        vertex_piezo1_open_probability=(
            solution.vertex_piezo1_open_probability.copy()
        ),
        volume_um3=solution.volume_um3,
        volume_error_fraction=solution.volume_error_fraction,
        internal_pressure_n_per_um2=(
            solution.internal_pressure_n_per_um2
        ),
        axial_reaction_force_n=-solution.axial_reaction_force_n,
        maximum_contact_penetration_um=(
            solution.maximum_contact_penetration_um
        ),
        total_energy_n_um=solution.total_energy_n_um,
        converged=solution.converged,
        iterations=solution.iterations,
        gradient_inf_norm_n=solution.gradient_inf_norm_n,
    )


FIGURE_WIDTH_IN = 15.6
FIGURE_HEIGHT_IN = 8.4
PANEL_WIDTH_IN = 4.2
PANEL_HEIGHT_IN = 3.0
PANEL_LEFTS_IN = (0.7, 5.7, 10.7)
TOP_PANEL_BOTTOM_IN = 4.72
BOTTOM_PANEL_BOTTOM_IN = 0.62

STYLE = None if StyleSpec is None else StyleSpec(
    axis_box_size_in=(PANEL_WIDTH_IN, PANEL_HEIGHT_IN),
    tick_label_size=10.0,
    axis_label_size=11.0,
    annotation_font_size=10.0,
    sample_size_and_stat_font_size=10.0,
    in_axes_title_size=12.0,
    legend_font_size=9.0,
    axes_line_width=1.2,
    major_tick_length_pt=5.0,
    major_tick_width_pt=1.0,
    minor_tick_length_pt=3.0,
    minor_tick_width_pt=0.8,
    data_line_width=1.8,
    use_in_axes_title=True,
)


def _style_overrides() -> list[StyleOverride]:
    """Document every deliberate deviation from the single-panel defaults."""

    reasons = {
        "axis_box_size_in": (
            "Three quantitative panels must align under three 3D states on "
            "one journal-width canvas."
        ),
        "tick_label_size": "Compact multi-panel tick labels remain legible.",
        "axis_label_size": "Compact labels preserve plot area.",
        "annotation_font_size": "Annotations must not cover deterministic curves.",
        "sample_size_and_stat_font_size": (
            "No sample statistics are shown; this compact size is reserved "
            "for model annotations."
        ),
        "in_axes_title_size": "A-F panel titles identify the model outputs.",
        "legend_font_size": "Compact legends avoid overlap with the curves.",
        "axes_line_width": "Scaled to the smaller physical panel boxes.",
        "major_tick_length_pt": "Scaled to the smaller physical panel boxes.",
        "major_tick_width_pt": "Scaled to the smaller physical panel boxes.",
        "minor_tick_length_pt": "Scaled to the smaller physical panel boxes.",
        "minor_tick_width_pt": "Scaled to the smaller physical panel boxes.",
        "data_line_width": "Curves remain visible after journal-size reduction.",
        "use_in_axes_title": "A-F titles are required for the comparison layout.",
    }
    overrides: list[StyleOverride] = []
    for descriptor in fields(StyleSpec):
        field_name = descriptor.name
        if getattr(STYLE, field_name) != getattr(DEFAULT_STYLE, field_name):
            overrides.append(
                StyleOverride(
                    field=field_name,
                    reason=reasons[field_name],
                )
            )
    return overrides


STYLE_OVERRIDES = None if StyleSpec is None else _style_overrides()


def aperture_face_mask(
    solution: CellShellSolution,
    aperture: RoundedAperture,
) -> np.ndarray:
    """Select shell facets occupying the rounded aperture's axial zone."""

    positions = solution.positions_um
    face_centroids = (
        positions[solution.faces[:, 0]]
        + positions[solution.faces[:, 1]]
        + positions[solution.faces[:, 2]]
    ) / 3.0
    axial_half_window = (
        0.5 * aperture.plate_thickness_um
        + 0.5 * aperture.edge_radius_um
    )
    return np.abs(face_centroids[:, 0]) <= axial_half_window


def solution_record(
    solution: CellShellSolution,
    aperture: RoundedAperture,
    parameters: (
        CellShellParameters | AxisymmetricCellShellParameters
    ),
) -> dict[str, float | int | bool | str]:
    """Return one flat, unit-labelled summary row for CSV export."""

    aperture_mask = aperture_face_mask(solution, aperture)
    face_tension = solution.face_tension_n_per_um
    face_probability = piezo1_open_probability(
        face_tension,
        half_activation_tension_n_per_um=(
            parameters.piezo1_half_activation_tension_n_per_um
        ),
        slope_n_per_um=parameters.piezo1_activation_slope_n_per_um,
    )
    if np.any(aperture_mask):
        aperture_peak_tension = float(
            np.max(face_tension[aperture_mask])
        )
        aperture_mean_tension = float(
            np.mean(face_tension[aperture_mask])
        )
        aperture_peak_probability = float(
            np.max(face_probability[aperture_mask])
        )
        aperture_face_count = int(np.count_nonzero(aperture_mask))
    else:
        aperture_peak_tension = float("nan")
        aperture_mean_tension = float("nan")
        aperture_peak_probability = float("nan")
        aperture_face_count = 0

    volume_centroid = enclosed_volume_centroid_and_gradients(
        solution.positions_um,
        solution.faces,
    )[1]
    return {
        "stable_branch": (
            "entry"
            if solution.target_x_um < -1.0e-9
            else (
                "symmetric_transition"
                if abs(solution.target_x_um) <= 1.0e-9
                else "exit"
            )
        ),
        "target_x_um": solution.target_x_um,
        "centroid_x_um": float(volume_centroid[0]),
        "peak_tension_nN_per_um": float(np.max(face_tension)),
        "aperture_peak_tension_nN_per_um": aperture_peak_tension,
        "aperture_mean_tension_nN_per_um": aperture_mean_tension,
        "peak_piezo1_proxy_probability": float(
            np.max(face_probability)
        ),
        "aperture_peak_piezo1_proxy_probability": (
            aperture_peak_probability
        ),
        "internal_pressure_Pa": (
            1000.0 * solution.internal_pressure_n_per_um2
        ),
        "axial_reaction_force_nN": solution.axial_reaction_force_n,
        "volume_error_percent": (
            100.0 * solution.volume_error_fraction
        ),
        "maximum_contact_penetration_um": (
            solution.maximum_contact_penetration_um
        ),
        "minimum_face_area_ratio": float(
            np.min(solution.face_area_ratio)
        ),
        "maximum_face_area_ratio": float(
            np.max(solution.face_area_ratio)
        ),
        "aperture_face_count": aperture_face_count,
        "converged": solution.converged,
        "iterations": solution.iterations,
        "gradient_inf_norm_nN": solution.gradient_inf_norm_n,
    }


def write_study_outputs(
    solutions: list[CellShellSolution],
    aperture: RoundedAperture,
    parameters: (
        CellShellParameters | AxisymmetricCellShellParameters
    ),
    output_prefix: Path,
) -> tuple[Path, Path, Path]:
    """Write human-readable summaries, full states, and model parameters."""

    if not solutions:
        raise ValueError("solutions must not be empty")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    records = [
        solution_record(solution, aperture, parameters)
        for solution in solutions
    ]
    summary_path = output_prefix.with_name(
        f"{output_prefix.name}_summary.csv"
    )
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    states_path = output_prefix.with_name(
        f"{output_prefix.name}_states.npz"
    )
    np.savez_compressed(
        states_path,
        targets_um=np.array(
            [solution.target_x_um for solution in solutions]
        ),
        positions_um=np.stack(
            [solution.positions_um for solution in solutions]
        ),
        faces=solutions[0].faces,
        face_area_ratio=np.stack(
            [solution.face_area_ratio for solution in solutions]
        ),
        face_tension_nN_per_um=np.stack(
            [solution.face_tension_n_per_um for solution in solutions]
        ),
        vertex_tension_nN_per_um=np.stack(
            [solution.vertex_tension_n_per_um for solution in solutions]
        ),
        vertex_piezo1_proxy_probability=np.stack(
            [
                solution.vertex_piezo1_open_probability
                for solution in solutions
            ]
        ),
    )

    parameter_path = output_prefix.with_name(
        f"{output_prefix.name}_parameters.csv"
    )
    parameter_rows: list[tuple[str, float | int | str]] = [
        (
            f"cell_shell.{descriptor.name}",
            getattr(parameters, descriptor.name),
        )
        for descriptor in fields(parameters)
    ]
    parameter_rows.extend(
        (
            f"aperture.{descriptor.name}",
            getattr(aperture, descriptor.name),
        )
        for descriptor in fields(RoundedAperture)
    )
    parameter_rows.extend(
        (
            ("piezo1_mapping.type", "phenomenological_logistic_proxy"),
            (
                "piezo1_mapping.interpretation",
                "not_direct_nuclear_envelope_Piezo1_probability",
            ),
        )
    )
    with parameter_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(("parameter", "value"))
        writer.writerows(parameter_rows)
    return summary_path, states_path, parameter_path


def _add_panel_axis(
    figure: plt.Figure,
    column: int,
    *,
    top: bool,
    projection: str | None = None,
) -> plt.Axes:
    """Create one explicitly positioned top or bottom panel."""

    left = PANEL_LEFTS_IN[column] / FIGURE_WIDTH_IN
    bottom_in = TOP_PANEL_BOTTOM_IN if top else BOTTOM_PANEL_BOTTOM_IN
    bottom = bottom_in / FIGURE_HEIGHT_IN
    return figure.add_axes(
        (
            left,
            bottom,
            PANEL_WIDTH_IN / FIGURE_WIDTH_IN,
            PANEL_HEIGHT_IN / FIGURE_HEIGHT_IN,
        ),
        projection=projection,
    )


def _add_rounded_aperture_surface(
    axis: plt.Axes,
    aperture: RoundedAperture,
    *,
    outer_radius_um: float = 5.5,
) -> None:
    """Render the translucent plate faces and rounded pore lip."""

    plate_color = "#AAB4C2"
    plate_edge = "#4E5968"
    half_thickness = 0.5 * aperture.plate_thickness_um
    inner_face_radius = (
        aperture.pore_radius_um + aperture.edge_radius_um
    )
    angular_coordinate = np.linspace(0.0, 2.0 * np.pi, 80)
    radial_coordinate = np.linspace(
        inner_face_radius,
        outer_radius_um,
        20,
    )
    angle_grid, radius_grid = np.meshgrid(
        angular_coordinate,
        radial_coordinate,
    )
    face_y = radius_grid * np.cos(angle_grid)
    face_z = radius_grid * np.sin(angle_grid)
    for axial_sign in (-1.0, 1.0):
        face_x = np.full_like(
            face_y,
            axial_sign * half_thickness,
        )
        axis.plot_surface(
            face_x,
            face_y,
            face_z,
            color=plate_color,
            alpha=0.16,
            linewidth=0.0,
            shade=False,
            antialiased=True,
        )

    straight_half_length = (
        half_thickness - aperture.edge_radius_um
    )
    lip_angle = np.linspace(0.0, 0.5 * np.pi, 24)
    revolve_angle = np.linspace(0.0, 2.0 * np.pi, 80)
    lip_grid, revolve_grid = np.meshgrid(
        lip_angle,
        revolve_angle,
        indexing="ij",
    )
    for axial_sign in (-1.0, 1.0):
        lip_x = axial_sign * (
            straight_half_length
            + aperture.edge_radius_um * np.sin(lip_grid)
        )
        lip_radius = (
            aperture.pore_radius_um
            + aperture.edge_radius_um
            - aperture.edge_radius_um * np.cos(lip_grid)
        )
        lip_y = lip_radius * np.cos(revolve_grid)
        lip_z = lip_radius * np.sin(revolve_grid)
        axis.plot_surface(
            lip_x,
            lip_y,
            lip_z,
            color=plate_color,
            alpha=0.30,
            linewidth=0.0,
            shade=False,
            antialiased=True,
        )

    if straight_half_length > 1.0e-12:
        axial_coordinate = np.linspace(
            -straight_half_length,
            straight_half_length,
            12,
        )
        axial_grid, revolve_grid = np.meshgrid(
            axial_coordinate,
            revolve_angle,
            indexing="ij",
        )
        bore_y = (
            aperture.pore_radius_um * np.cos(revolve_grid)
        )
        bore_z = (
            aperture.pore_radius_um * np.sin(revolve_grid)
        )
        axis.plot_surface(
            axial_grid,
            bore_y,
            bore_z,
            color=plate_color,
            alpha=0.30,
            linewidth=0.0,
            shade=False,
        )

    midplane_y = (
        aperture.pore_radius_um * np.cos(angular_coordinate)
    )
    midplane_z = (
        aperture.pore_radius_um * np.sin(angular_coordinate)
    )
    axis.plot(
        np.zeros_like(angular_coordinate),
        midplane_y,
        midplane_z,
        color=plate_edge,
        linewidth=0.9,
        alpha=0.8,
    )


def _plot_cell_state(
    axis: plt.Axes,
    solution: CellShellSolution,
    aperture: RoundedAperture,
    *,
    panel_letter: str,
    state_label: str,
    normalization: mcolors.Normalize,
    colormap: mcolors.Colormap,
    x_limits: tuple[float, float],
) -> None:
    """Draw one mesh-resolved quasi-static cell state."""

    _add_rounded_aperture_surface(axis, aperture)
    positions = solution.positions_um
    surface = axis.plot_trisurf(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        triangles=solution.faces,
        cmap=colormap,
        norm=normalization,
        linewidth=0.22,
        edgecolor=(0.08, 0.10, 0.14, 0.34),
        antialiased=True,
        shade=False,
    )
    surface.set_array(solution.face_tension_n_per_um)
    surface.set_clim(normalization.vmin, normalization.vmax)
    surface.set_alpha(0.98)

    volume_centroid = enclosed_volume_centroid_and_gradients(
        solution.positions_um,
        solution.faces,
    )[1]
    axis.set_title(
        (
            f"{panel_letter}  {state_label}\n"
            rf"stable branch; $x_V={volume_centroid[0]:+.1f}$ $\mu$m"
        ),
        loc="left",
        fontsize=12,
        pad=0,
        y=0.93,
        fontweight="normal",
    )
    axis.set_axis_off()
    axis.set_proj_type("persp")
    axis.view_init(elev=22, azim=-76)
    axis.set_xlim(*x_limits)
    axis.set_ylim(-5.6, 5.6)
    axis.set_zlim(-5.6, 5.6)
    axis.set_box_aspect(
        (
            x_limits[1] - x_limits[0],
            11.2,
            11.2,
        )
    )


def _style_quantitative_axis(
    axis: plt.Axes,
    title: str,
) -> None:
    """Apply the validated compact style to one quantitative panel."""

    apply_axes_style(axis, style=STYLE)
    axis.set_title(title, loc="left", pad=7)


def _plot_stable_branch_series(
    axis: plt.Axes,
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    color: str,
    marker: str,
    label: str,
    linestyle: str = "-",
) -> list[plt.Line2D]:
    """Plot entry/transition/exit equilibria without false connecting lines."""

    finite = np.isfinite(y_values)
    entry = finite & (x_values < -1.0e-8)
    transition = finite & (np.abs(x_values) <= 1.0e-8)
    exit_branch = finite & (x_values > 1.0e-8)
    handles: list[plt.Line2D] = []
    for mask, branch_label in (
        (entry, label),
        (exit_branch, "_nolegend_"),
    ):
        if not np.any(mask):
            continue
        handles.extend(
            axis.plot(
                x_values[mask],
                y_values[mask],
                color=color,
                marker=marker,
                markersize=4.5,
                linewidth=STYLE.data_line_width,
                linestyle=linestyle,
                label=branch_label,
            )
        )
    if np.any(transition):
        axis.plot(
            x_values[transition],
            y_values[transition],
            color=color,
            marker=marker,
            markersize=5.2,
            linestyle="none",
            label="_nolegend_",
        )
    return handles[:1]


def create_study_figure(
    solutions: list[CellShellSolution],
    aperture: RoundedAperture,
    parameters: (
        CellShellParameters | AxisymmetricCellShellParameters
    ),
) -> tuple[plt.Figure, list[plt.Axes]]:
    """Create the A-F 3D-state and quantitative summary figure."""

    if len(solutions) < 3:
        raise ValueError("at least three solutions are required")
    records = [
        solution_record(solution, aperture, parameters)
        for solution in solutions
    ]
    targets = np.array(
        [float(record["centroid_x_um"]) for record in records]
    )
    snapshot_targets = (-3.0, 0.0, 3.0)
    snapshot_indices = [
        int(np.argmin(np.abs(targets - snapshot_target)))
        for snapshot_target in snapshot_targets
    ]
    snapshot_solutions = [
        solutions[index] for index in snapshot_indices
    ]
    global_x_min = min(
        float(np.min(solution.positions_um[:, 0]))
        for solution in snapshot_solutions
    )
    global_x_max = max(
        float(np.max(solution.positions_um[:, 0]))
        for solution in snapshot_solutions
    )
    x_padding = 0.6
    x_limits = (
        min(global_x_min - x_padding, -5.8),
        max(global_x_max + x_padding, 5.8),
    )

    peak_tensions = np.array(
        [float(record["peak_tension_nN_per_um"]) for record in records]
    )
    color_maximum = max(
        0.10,
        float(np.nanmax(peak_tensions)),
    )
    normalization = mcolors.Normalize(
        vmin=0.0,
        vmax=color_maximum,
    )
    colormap = plt.get_cmap("viridis")

    figure = plt.figure(
        figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN),
        facecolor="#FFFFFF",
        constrained_layout=False,
    )
    for column, (solution, panel_letter, state_label) in enumerate(
        zip(
            snapshot_solutions,
            ("A", "B", "C"),
            ("Entry", "Half transit", "Exit-side transit"),
        )
    ):
        axis = _add_panel_axis(
            figure,
            column,
            top=True,
            projection="3d",
        )
        _plot_cell_state(
            axis,
            solution,
            aperture,
            panel_letter=panel_letter,
            state_label=state_label,
            normalization=normalization,
            colormap=colormap,
            x_limits=x_limits,
        )

    colorbar_axis = figure.add_axes(
        (
            1.45 / FIGURE_WIDTH_IN,
            4.34 / FIGURE_HEIGHT_IN,
            12.70 / FIGURE_WIDTH_IN,
            0.14 / FIGURE_HEIGHT_IN,
        )
    )
    scalar_mappable = plt.cm.ScalarMappable(
        norm=normalization,
        cmap=colormap,
    )
    colorbar = figure.colorbar(
        scalar_mappable,
        cax=colorbar_axis,
        orientation="horizontal",
    )
    colorbar.set_label(
        r"Predicted effective membrane-cortex tension (nN $\mu$m$^{-1}$)",
        fontsize=10,
        labelpad=3,
    )
    colorbar.ax.tick_params(
        labelsize=9,
        direction="in",
        length=4,
        width=0.8,
    )

    quantitative_axes = [
        _add_panel_axis(figure, column, top=False)
        for column in range(3)
    ]
    aperture_peak_tension = np.array(
        [
            float(record["aperture_peak_tension_nN_per_um"])
            for record in records
        ]
    )
    tension_axis = quantitative_axes[0]
    tension_axis.axvspan(
        -0.5 * aperture.plate_thickness_um,
        0.5 * aperture.plate_thickness_um,
        color="#D6DCE5",
        alpha=0.35,
        linewidth=0.0,
    )
    tension_axis.axhspan(
        0.7,
        1.4,
        color="#E69F00",
        alpha=0.16,
        linewidth=0.0,
        label="requested 0.7–1.4 range",
    )
    _plot_stable_branch_series(
        tension_axis,
        targets,
        peak_tensions,
        color="#1B4F72",
        marker="o",
        label="whole-cell peak",
    )
    _plot_stable_branch_series(
        tension_axis,
        targets,
        aperture_peak_tension,
        color="#C44E52",
        marker="s",
        label="aperture-zone peak",
    )
    tension_axis.set_xlabel(
        r"Cell volume-centroid position, $x_V$ ($\mu$m)"
    )
    tension_axis.set_ylabel(r"Tension (nN $\mu$m$^{-1}$)")
    tension_axis.set_xlim(float(np.min(targets)), float(np.max(targets)))
    tension_axis.set_ylim(
        0.0,
        max(1.5, 1.08 * float(np.nanmax(peak_tensions))),
    )
    tension_axis.legend(frameon=False, loc="upper left")
    _style_quantitative_axis(
        tension_axis,
        "D  Stable-branch tension (gaps: snap-through)",
    )

    force = np.array(
        [float(record["axial_reaction_force_nN"]) for record in records]
    )
    pressure = np.array(
        [float(record["internal_pressure_Pa"]) for record in records]
    )
    load_axis = quantitative_axes[1]
    load_axis.axvspan(
        -0.5 * aperture.plate_thickness_um,
        0.5 * aperture.plate_thickness_um,
        color="#D6DCE5",
        alpha=0.35,
        linewidth=0.0,
    )
    force_line = _plot_stable_branch_series(
        load_axis,
        targets,
        force,
        color="#0072B2",
        marker="o",
        label="axial reaction",
    )
    load_axis.set_xlabel(
        r"Cell volume-centroid position, $x_V$ ($\mu$m)"
    )
    load_axis.set_ylabel("Axial reaction force (nN)", color="#0072B2")
    load_axis.tick_params(axis="y", labelcolor="#0072B2")
    load_axis.set_xlim(float(np.min(targets)), float(np.max(targets)))
    load_axis.set_ylim(
        min(-0.05, 1.08 * float(np.min(force))),
        max(0.5, 1.12 * float(np.max(force))),
    )
    _style_quantitative_axis(
        load_axis,
        "E  Quasi-static load and pressure",
    )
    pressure_axis = load_axis.twinx()
    pressure_line = _plot_stable_branch_series(
        pressure_axis,
        targets,
        pressure,
        color="#D55E00",
        marker="^",
        linestyle="--",
        label="internal pressure (Pa)",
    )
    pressure_axis.set_ylabel("")
    pressure_axis.tick_params(
        axis="y",
        labelcolor="#D55E00",
        direction="out",
        length=STYLE.major_tick_length_pt,
        width=STYLE.major_tick_width_pt,
        labelsize=STYLE.tick_label_size,
    )
    pressure_axis.spines["right"].set_linewidth(STYLE.axes_line_width)
    pressure_axis.set_ylim(
        min(0.0, 1.08 * float(np.min(pressure))),
        max(25.0, 1.12 * float(np.max(pressure))),
    )
    load_axis.legend(
        force_line + pressure_line,
        [line.get_label() for line in force_line + pressure_line],
        frameon=False,
        loc="upper left",
    )

    global_probability = np.array(
        [
            float(record["peak_piezo1_proxy_probability"])
            for record in records
        ]
    )
    aperture_probability = np.array(
        [
            float(
                record[
                    "aperture_peak_piezo1_proxy_probability"
                ]
            )
            for record in records
        ]
    )
    gating_axis = quantitative_axes[2]
    gating_axis.axvspan(
        -0.5 * aperture.plate_thickness_um,
        0.5 * aperture.plate_thickness_um,
        color="#D6DCE5",
        alpha=0.35,
        linewidth=0.0,
    )
    _plot_stable_branch_series(
        gating_axis,
        targets,
        global_probability,
        color="#1B4F72",
        marker="o",
        label="whole-cell peak proxy",
    )
    _plot_stable_branch_series(
        gating_axis,
        targets,
        aperture_probability,
        color="#C44E52",
        marker="s",
        label="aperture-zone proxy",
    )
    gating_axis.axhline(
        0.5,
        color="#6B7280",
        linestyle=":",
        linewidth=1.2,
    )
    gating_axis.set_xlabel(
        r"Cell volume-centroid position, $x_V$ ($\mu$m)"
    )
    gating_axis.set_ylabel("")
    gating_axis.set_xlim(float(np.min(targets)), float(np.max(targets)))
    gating_axis.set_ylim(0.0, 1.0)
    gating_axis.legend(frameon=False, loc="upper left")
    _style_quantitative_axis(
        gating_axis,
        (
            "F  Stable-branch Piezo1 proxy "
            rf"($T_{{50}}={parameters.piezo1_half_activation_tension_n_per_um:.1f}$)"
        ),
    )
    return figure, quantitative_axes


def run_default_study(
    *,
    output_directory: Path,
    pore_diameter_um: float = 2.4,
    max_iterations: int = 2800,
) -> tuple[list[CellShellSolution], tuple[Path, ...]]:
    """Solve, verify, render, and export the default v8 first-slice study."""

    parameters = AxisymmetricCellShellParameters()
    aperture = RoundedAperture(
        pore_diameter_um=pore_diameter_um,
        plate_thickness_um=1.0,
        edge_radius_um=0.5,
    )
    model = AxisymmetricQuasiStaticCellShellModel(
        parameters,
        aperture,
    )
    entry_solutions = [
        model.solve(
            target_x_um=target,
            initial_state=model.initial_state(target),
            max_iterations=max_iterations,
        )
        for target in (-5.0, -4.0, -3.0)
    ]
    transition_solution = model.solve_symmetric_transition(
        max_iterations=max_iterations,
    )
    exit_solutions = [
        mirror_solution_across_aperture(solution)
        for solution in reversed(entry_solutions)
    ]
    solutions = [
        *entry_solutions,
        transition_solution,
        *exit_solutions,
    ]
    if not all(solution.converged for solution in solutions):
        failed_targets = [
            solution.target_x_um
            for solution in solutions
            if not solution.converged
        ]
        raise RuntimeError(
            f"quasi-static solve did not converge at {failed_targets}"
        )
    if max(
        abs(solution.volume_error_fraction)
        for solution in solutions
    ) > 2.0e-3:
        raise RuntimeError("volume conservation check failed")
    if max(
        solution.maximum_contact_penetration_um
        for solution in solutions
    ) > 0.03:
        raise RuntimeError("rigid-aperture contact check failed")

    output_prefix = (
        output_directory / "v8_quasistatic_cell_shell"
    )
    summary_path, states_path, parameter_path = write_study_outputs(
        solutions,
        aperture,
        parameters,
        output_prefix,
    )
    figure, quantitative_axes = create_study_figure(
        solutions,
        aperture,
        parameters,
    )
    export_paths = export_figure(
        figure,
        quantitative_axes,
        output_prefix,
        style=STYLE,
        overrides=STYLE_OVERRIDES,
    )
    pdf_path = output_prefix.with_suffix(".pdf")
    figure.savefig(
        pdf_path,
        format="pdf",
        facecolor="#FFFFFF",
        edgecolor="#FFFFFF",
        bbox_inches=None,
    )
    plt.close(figure)
    return solutions, (
        export_paths.png,
        export_paths.svg,
        pdf_path,
        export_paths.manifest,
        summary_path,
        states_path,
        parameter_path,
    )


def main() -> None:
    """Run the default reproducible v8 first-slice model study."""

    parser = argparse.ArgumentParser(
        description=(
            "Solve the v8 quasi-static effective cell shell and export "
            "the A-F model figure."
        )
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--pore-diameter-um",
        type=float,
        default=2.4,
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=2800,
    )
    arguments = parser.parse_args()
    solutions, generated_paths = run_default_study(
        output_directory=arguments.output_directory.resolve(),
        pore_diameter_um=arguments.pore_diameter_um,
        max_iterations=arguments.max_iterations,
    )
    records = [
        solution_record(
            solution,
            RoundedAperture(
                arguments.pore_diameter_um,
                1.0,
                0.5,
            ),
            AxisymmetricCellShellParameters(),
        )
        for solution in solutions
    ]
    predicted_peak = max(
        float(record["peak_tension_nN_per_um"])
        for record in records
    )
    print("Generated:")
    for path in generated_paths:
        print(path)
    print(
        "All stable branch states converged; maximum volume error = "
        f"{max(abs(s.volume_error_fraction) for s in solutions):.3%}; "
        "maximum contact penetration = "
        f"{max(s.maximum_contact_penetration_um for s in solutions):.4f} um."
    )
    print(
        "Predicted passive quasi-static peak tension = "
        f"{predicted_peak:.3f} nN/um."
    )
    if predicted_peak < 0.7:
        print(
            "Interpretation: the passive first slice remains below the "
            "requested 0.7-1.4 nN/um range; pressure/flow loading is "
            "required before quantitative gating claims."
        )


if __name__ == "__main__":
    main()
