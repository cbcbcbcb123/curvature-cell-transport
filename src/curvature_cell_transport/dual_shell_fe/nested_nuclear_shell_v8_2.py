#!/usr/bin/env python3
"""v8.2 explicit nuclear-envelope/lamina shell inside the v8 cell.

This first v8.2 slice nests a triangulated nuclear shell inside the verified
rounded v8 aperture morphology.  Nuclear geometry is explicit, while
cell-to-nucleus loading is reduced to a transparent cytoplasmic pressure
transmission factor.  The nuclear output is an effective envelope/lamina
in-plane resultant, not a uniquely inferred lipid-bilayer tension.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from pressure_loaded_cell_shell_v8_1 import (
    PressureLoadedParameters,
    PressureSweepResult,
    solve_pressure_sweep,
)
from quasistatic_cell_shell_v8 import (
    RoundedAperture,
    enclosed_volume_centroid_and_gradients,
    piezo1_open_probability,
    triangle_areas_and_gradients,
)


@dataclass(frozen=True)
class NuclearShellParameters:
    """Geometry and effective mechanics of the nested nuclear shell."""

    equivalent_radius_um: float = 2.5
    axial_scale_from_cell: float = 0.62
    radial_scale_from_cell: float = 0.55
    effective_modulus_n_per_um: float = 1.0
    baseline_tensile_strain: float = 0.25
    cytoplasmic_pressure_transmission: float = 1.0
    piezo1_half_activation_tension_n_per_um: float = 1.4
    piezo1_activation_slope_n_per_um: float = 0.7

    def __post_init__(self) -> None:
        if self.equivalent_radius_um <= 0.0:
            raise ValueError("equivalent_radius_um must be positive")
        if not 0.0 < self.axial_scale_from_cell < 1.0:
            raise ValueError(
                "axial_scale_from_cell must lie between 0 and 1"
            )
        if not 0.0 < self.radial_scale_from_cell < 1.0:
            raise ValueError(
                "radial_scale_from_cell must lie between 0 and 1"
            )
        if self.effective_modulus_n_per_um <= 0.0:
            raise ValueError(
                "effective_modulus_n_per_um must be positive"
            )
        if not 0.0 <= self.cytoplasmic_pressure_transmission <= 1.0:
            raise ValueError(
                "cytoplasmic_pressure_transmission must lie in [0, 1]"
            )


@dataclass(frozen=True)
class NuclearShellState:
    """One pressure-calibrated explicit nuclear shell."""

    pressure_drop_pa: float
    outer_cell_result: PressureSweepResult
    positions_um: np.ndarray
    faces: np.ndarray
    face_area_ratio: np.ndarray
    face_geometric_resultant_n_per_um: np.ndarray
    pressure_resultant_increment_n_per_um: float
    face_signed_resultant_n_per_um: np.ndarray
    face_tensile_resultant_n_per_um: np.ndarray
    face_piezo1_open_probability: np.ndarray
    aperture_face_mask: np.ndarray
    minimum_outer_cell_clearance_um: float
    maximum_aperture_penetration_um: float

    @property
    def aperture_peak_tensile_resultant_n_per_um(self) -> float:
        return float(
            np.max(
                self.face_tensile_resultant_n_per_um[
                    self.aperture_face_mask
                ]
            )
        )

    @property
    def aperture_mean_tensile_resultant_n_per_um(self) -> float:
        return float(
            np.mean(
                self.face_tensile_resultant_n_per_um[
                    self.aperture_face_mask
                ]
            )
        )

    @property
    def aperture_peak_piezo1_open_probability(self) -> float:
        return float(
            np.max(
                self.face_piezo1_open_probability[
                    self.aperture_face_mask
                ]
            )
        )


def transmitted_pressure_resultant_n_per_um(
    *,
    pressure_drop_pa: float,
    nuclear_radius_um: float,
    transmission_fraction: float,
) -> float:
    """Return the Young--Laplace nuclear resultant increment."""

    if pressure_drop_pa < 0.0:
        raise ValueError("pressure_drop_pa must be non-negative")
    if nuclear_radius_um <= 0.0:
        raise ValueError("nuclear_radius_um must be positive")
    if not 0.0 <= transmission_fraction <= 1.0:
        raise ValueError("transmission_fraction must lie in [0, 1]")
    return float(
        transmission_fraction
        * (pressure_drop_pa / 1000.0)
        * nuclear_radius_um
        / 2.0
    )


def _reference_sphere_positions(
    *,
    radius_um: float,
    profile_node_count: int,
    azimuthal_node_count: int,
    center_um: np.ndarray,
) -> np.ndarray:
    """Build a sphere with the same ring ordering as the v8 shell."""

    coordinate = np.linspace(-1.0, 1.0, profile_node_count)
    azimuth = np.linspace(
        0.0,
        2.0 * np.pi,
        azimuthal_node_count,
        endpoint=False,
    )
    vertices: list[list[float]] = [
        [
            float(center_um[0] - radius_um),
            float(center_um[1]),
            float(center_um[2]),
        ]
    ]
    for profile_index in range(1, profile_node_count - 1):
        axial = radius_um * coordinate[profile_index]
        radial = radius_um * np.sqrt(
            max(1.0 - coordinate[profile_index] ** 2, 0.0)
        )
        vertices.extend(
            [
                [
                    float(center_um[0] + axial),
                    float(center_um[1] + radial * np.cos(phi)),
                    float(center_um[2] + radial * np.sin(phi)),
                ]
                for phi in azimuth
            ]
        )
    vertices.append(
        [
            float(center_um[0] + radius_um),
            float(center_um[1]),
            float(center_um[2]),
        ]
    )
    return np.asarray(vertices, dtype=float)


def _nested_nuclear_positions(
    outer_positions_um: np.ndarray,
    outer_faces: np.ndarray,
    parameters: NuclearShellParameters,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale the verified outer morphology into an explicit inner shell."""

    center = enclosed_volume_centroid_and_gradients(
        outer_positions_um,
        outer_faces,
    )[1]
    scale = np.array(
        [
            parameters.axial_scale_from_cell,
            parameters.radial_scale_from_cell,
            parameters.radial_scale_from_cell,
        ]
    )
    positions = center + (outer_positions_um - center) * scale
    return positions, center


def _outer_cell_clearance_um(
    nuclear_positions_um: np.ndarray,
    outer_positions_um: np.ndarray,
    *,
    profile_node_count: int,
    azimuthal_node_count: int,
) -> float:
    """Measure radial nuclear-to-cell clearance on the common symmetry axis."""

    ring_count = profile_node_count - 2
    outer_x = np.concatenate(
        (
            np.array([outer_positions_um[0, 0]]),
            np.array(
                [
                    outer_positions_um[
                        1 + ring_index * azimuthal_node_count,
                        0,
                    ]
                    for ring_index in range(ring_count)
                ]
            ),
            np.array([outer_positions_um[-1, 0]]),
        )
    )
    outer_radius = np.concatenate(
        (
            np.array([0.0]),
            np.array(
                [
                    np.linalg.norm(
                        outer_positions_um[
                            1
                            + ring_index
                            * azimuthal_node_count,
                            1:3,
                        ]
                    )
                    for ring_index in range(ring_count)
                ]
            ),
            np.array([0.0]),
        )
    )
    nuclear_radius = np.linalg.norm(
        nuclear_positions_um[:, 1:3],
        axis=1,
    )
    available_radius = np.interp(
        nuclear_positions_um[:, 0],
        outer_x,
        outer_radius,
    )
    return float(np.min(available_radius - nuclear_radius))


def build_nested_nuclear_shell(
    outer_result: PressureSweepResult,
    outer_parameters: PressureLoadedParameters,
    aperture: RoundedAperture,
    nuclear_parameters: NuclearShellParameters,
) -> NuclearShellState:
    """Evaluate nuclear envelope/lamina resultants at one pressure."""

    outer_solution = outer_result.solution
    positions, center = _nested_nuclear_positions(
        outer_solution.positions_um,
        outer_solution.faces,
        nuclear_parameters,
    )
    reference_positions = _reference_sphere_positions(
        radius_um=nuclear_parameters.equivalent_radius_um,
        profile_node_count=outer_parameters.profile_node_count,
        azimuthal_node_count=outer_parameters.azimuthal_node_count,
        center_um=center,
    )
    current_area = triangle_areas_and_gradients(
        positions,
        outer_solution.faces,
    )[0]
    reference_area = triangle_areas_and_gradients(
        reference_positions,
        outer_solution.faces,
    )[0]
    area_ratio = current_area / reference_area
    prestress = (
        nuclear_parameters.effective_modulus_n_per_um
        * nuclear_parameters.baseline_tensile_strain
    )
    geometric_resultant = (
        prestress
        + 0.5
        * nuclear_parameters.effective_modulus_n_per_um
        * np.log(area_ratio)
    )
    pressure_increment = transmitted_pressure_resultant_n_per_um(
        pressure_drop_pa=outer_result.pressure_drop_pa,
        nuclear_radius_um=nuclear_parameters.equivalent_radius_um,
        transmission_fraction=(
            nuclear_parameters.cytoplasmic_pressure_transmission
        ),
    )
    signed_resultant = geometric_resultant + pressure_increment
    tensile_resultant = np.maximum(signed_resultant, 0.0)
    probability = piezo1_open_probability(
        tensile_resultant,
        half_activation_tension_n_per_um=(
            nuclear_parameters
            .piezo1_half_activation_tension_n_per_um
        ),
        slope_n_per_um=(
            nuclear_parameters.piezo1_activation_slope_n_per_um
        ),
    )
    face_centroids = (
        positions[outer_solution.faces[:, 0]]
        + positions[outer_solution.faces[:, 1]]
        + positions[outer_solution.faces[:, 2]]
    ) / 3.0
    aperture_half_window = (
        0.5 * aperture.plate_thickness_um
        + 0.5 * aperture.edge_radius_um
    )
    aperture_mask = (
        np.abs(face_centroids[:, 0]) <= aperture_half_window
    )
    face_penetration = aperture.penetration_and_gradient(
        face_centroids
    )[0]
    vertex_penetration = aperture.penetration_and_gradient(
        positions
    )[0]
    return NuclearShellState(
        pressure_drop_pa=outer_result.pressure_drop_pa,
        outer_cell_result=outer_result,
        positions_um=positions,
        faces=outer_solution.faces.copy(),
        face_area_ratio=area_ratio,
        face_geometric_resultant_n_per_um=geometric_resultant,
        pressure_resultant_increment_n_per_um=pressure_increment,
        face_signed_resultant_n_per_um=signed_resultant,
        face_tensile_resultant_n_per_um=tensile_resultant,
        face_piezo1_open_probability=probability,
        aperture_face_mask=aperture_mask,
        minimum_outer_cell_clearance_um=_outer_cell_clearance_um(
            positions,
            outer_solution.positions_um,
            profile_node_count=outer_parameters.profile_node_count,
            azimuthal_node_count=(
                outer_parameters.azimuthal_node_count
            ),
        ),
        maximum_aperture_penetration_um=float(
            max(
                np.max(face_penetration),
                np.max(vertex_penetration),
                0.0,
            )
        ),
    )


def solve_nested_nuclear_sweep(
    nuclear_parameters: NuclearShellParameters,
    outer_parameters: PressureLoadedParameters,
    aperture: RoundedAperture,
    *,
    pressure_drops_pa: list[float] | np.ndarray,
    max_iterations: int = 2800,
) -> list[NuclearShellState]:
    """Generate explicit nested nuclear states across a pressure sweep."""

    outer_results = solve_pressure_sweep(
        outer_parameters,
        aperture,
        pressure_drops_pa=pressure_drops_pa,
        target_x_um=0.0,
        max_iterations=max_iterations,
    )
    states = [
        build_nested_nuclear_shell(
            outer_result,
            outer_parameters,
            aperture,
            nuclear_parameters,
        )
        for outer_result in outer_results
    ]
    if min(
        state.minimum_outer_cell_clearance_um for state in states
    ) <= 0.0:
        raise RuntimeError("nuclear shell intersects the outer cell shell")
    if max(
        state.maximum_aperture_penetration_um for state in states
    ) > 0.0:
        raise RuntimeError("nuclear shell intersects the rigid aperture")
    return states


def nuclear_state_record(
    state: NuclearShellState,
) -> dict[str, float]:
    """Flatten one nested nuclear state into a unit-labelled record."""

    aperture_signed = state.face_signed_resultant_n_per_um[
        state.aperture_face_mask
    ]
    aperture_probability = state.face_piezo1_open_probability[
        state.aperture_face_mask
    ]
    aperture_area = state.face_area_ratio[state.aperture_face_mask]
    return {
        "pressure_drop_Pa": state.pressure_drop_pa,
        "outer_aperture_peak_tension_nN_per_um": (
            state.outer_cell_result
            .aperture_peak_tension_n_per_um
        ),
        "nuclear_pressure_increment_nN_per_um": (
            state.pressure_resultant_increment_n_per_um
        ),
        "nuclear_aperture_peak_signed_resultant_nN_per_um": float(
            np.max(aperture_signed)
        ),
        "nuclear_aperture_mean_signed_resultant_nN_per_um": float(
            np.mean(aperture_signed)
        ),
        "nuclear_aperture_min_signed_resultant_nN_per_um": float(
            np.min(aperture_signed)
        ),
        "nuclear_aperture_peak_tensile_resultant_nN_per_um": (
            state.aperture_peak_tensile_resultant_n_per_um
        ),
        "nuclear_aperture_mean_tensile_resultant_nN_per_um": (
            state.aperture_mean_tensile_resultant_n_per_um
        ),
        "nuclear_aperture_compressive_area_fraction": float(
            np.mean(aperture_signed < 0.0)
        ),
        "nuclear_aperture_peak_piezo1_proxy_probability": (
            state.aperture_peak_piezo1_open_probability
        ),
        "nuclear_aperture_mean_piezo1_proxy_probability": float(
            np.mean(aperture_probability)
        ),
        "nuclear_aperture_mean_area_ratio": float(
            np.mean(aperture_area)
        ),
        "minimum_nucleus_to_cell_clearance_um": (
            state.minimum_outer_cell_clearance_um
        ),
        "maximum_nucleus_aperture_penetration_um": (
            state.maximum_aperture_penetration_um
        ),
    }


def write_nested_nuclear_outputs(
    states: list[NuclearShellState],
    nuclear_parameters: NuclearShellParameters,
    outer_parameters: PressureLoadedParameters,
    aperture: RoundedAperture,
    output_prefix: Path,
) -> tuple[Path, Path, Path]:
    """Write summary, full state arrays, and parameter provenance."""

    if not states:
        raise ValueError("states must not be empty")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    records = [nuclear_state_record(state) for state in states]
    summary_path = output_prefix.with_name(
        f"{output_prefix.name}_summary.csv"
    )
    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)

    states_path = output_prefix.with_name(
        f"{output_prefix.name}_states.npz"
    )
    np.savez_compressed(
        states_path,
        pressure_drop_Pa=np.array(
            [state.pressure_drop_pa for state in states]
        ),
        outer_positions_um=np.stack(
            [
                state.outer_cell_result.solution.positions_um
                for state in states
            ]
        ),
        nuclear_positions_um=np.stack(
            [state.positions_um for state in states]
        ),
        faces=states[0].faces,
        nuclear_face_area_ratio=np.stack(
            [state.face_area_ratio for state in states]
        ),
        nuclear_face_signed_resultant_nN_per_um=np.stack(
            [
                state.face_signed_resultant_n_per_um
                for state in states
            ]
        ),
        nuclear_face_tensile_resultant_nN_per_um=np.stack(
            [
                state.face_tensile_resultant_n_per_um
                for state in states
            ]
        ),
        nuclear_face_piezo1_proxy_probability=np.stack(
            [
                state.face_piezo1_open_probability
                for state in states
            ]
        ),
        nuclear_aperture_face_mask=states[0].aperture_face_mask,
    )

    parameter_path = output_prefix.with_name(
        f"{output_prefix.name}_parameters.csv"
    )
    rows: list[tuple[str, float | int | str]] = [
        (
            f"nuclear_shell.{descriptor.name}",
            getattr(nuclear_parameters, descriptor.name),
        )
        for descriptor in fields(nuclear_parameters)
    ]
    rows.extend(
        (
            f"outer_cell.{descriptor.name}",
            getattr(outer_parameters, descriptor.name),
        )
        for descriptor in fields(outer_parameters)
    )
    rows.extend(
        (
            f"aperture.{descriptor.name}",
            getattr(aperture, descriptor.name),
        )
        for descriptor in fields(aperture)
    )
    rows.extend(
        (
            (
                "interpretation.nuclear_output",
                "effective nuclear-envelope/lamina in-plane resultant",
            ),
            (
                "interpretation.piezo1",
                "phenomenological proxy on tensile nuclear resultant",
            ),
            (
                "interpretation.transmission",
                "full cytoplasmic pressure transmission is an upper-bound "
                "scenario",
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
        writer.writerows(rows)
    return summary_path, states_path, parameter_path


def run_default_nested_nuclear_study(
    *,
    output_directory: Path,
    max_iterations: int = 2800,
) -> tuple[
    list[NuclearShellState],
    tuple[Path, Path, Path],
]:
    """Run the v8.2 0--700 Pa explicit nested-nucleus study."""

    nuclear_parameters = NuclearShellParameters()
    outer_parameters = PressureLoadedParameters()
    aperture = RoundedAperture(2.4, 1.0, 0.5)
    pressure_values = np.unique(
        np.concatenate(
            (
                np.arange(0.0, 700.0 + 25.0, 25.0),
                np.array([307.0, 636.0]),
            )
        )
    )
    states = solve_nested_nuclear_sweep(
        nuclear_parameters,
        outer_parameters,
        aperture,
        pressure_drops_pa=pressure_values,
        max_iterations=max_iterations,
    )
    paths = write_nested_nuclear_outputs(
        states,
        nuclear_parameters,
        outer_parameters,
        aperture,
        output_directory / "v8_2_nested_nuclear_shell",
    )
    return states, paths


def main() -> None:
    """Run v8.2 and report the nuclear response in the v8.1 load window."""

    parser = argparse.ArgumentParser(
        description="Run the v8.2 explicit nested nuclear-shell study."
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=2800,
    )
    arguments = parser.parse_args()
    states, paths = run_default_nested_nuclear_study(
        output_directory=arguments.output_directory.resolve(),
        max_iterations=arguments.max_iterations,
    )
    print("Generated:")
    for path in paths:
        print(path)
    for target_pressure in (0.0, 307.0, 636.0, 700.0):
        state = states[
            int(
                np.argmin(
                    np.abs(
                        np.array(
                            [item.pressure_drop_pa for item in states]
                        )
                        - target_pressure
                    )
                )
            )
        ]
        print(
            f"{state.pressure_drop_pa:.0f} Pa: "
            "nuclear aperture peak resultant="
            f"{state.aperture_peak_tensile_resultant_n_per_um:.3f} "
            "nN/um, Piezo1 proxy="
            f"{state.aperture_peak_piezo1_open_probability:.3f}"
        )
    print(
        "Minimum nucleus-to-cell clearance="
        f"{min(s.minimum_outer_cell_clearance_um for s in states):.3f} "
        "um; aperture penetration="
        f"{max(s.maximum_aperture_penetration_um for s in states):.4f} um."
    )


if __name__ == "__main__":
    main()
