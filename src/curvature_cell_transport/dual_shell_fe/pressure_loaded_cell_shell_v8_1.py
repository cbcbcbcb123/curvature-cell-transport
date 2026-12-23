#!/usr/bin/env python3
"""v8.1 Laplace-equivalent pressure calibration for the effective cell shell.

The publication path keeps the verified, rounded v8 aperture morphology and
maps a trans-aperture pressure drop to an effective shell-tension increment
with the Young--Laplace closure ``delta_T = delta_p * R / 2``.  This is the
same pressure scale used by Mukhopadhyay et al. (Immunity, 2024) to obtain
``p50 = 659 Pa`` from ``T50 = 1.4 nN/um`` and an 8.5-um PMN.

The earlier directional pressure-volume potential is retained below as an
experimental diagnostic because its analytical gradient is useful.  It is not
used by the default study: without the paper's viscous Stokes coupling, a
static position clamp lets that potential create non-physical thin tethers.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from dataclasses import fields
from pathlib import Path

import numpy as np
from scipy.special import expit

from quasistatic_cell_shell_v8 import (
    AxisymmetricCellShellParameters,
    AxisymmetricQuasiStaticCellShellModel,
    CellShellSolution,
    RoundedAperture,
    piezo1_open_probability,
    solution_record,
)


@dataclass(frozen=True)
class PressureLoadedParameters(AxisymmetricCellShellParameters):
    """Mechanical and loading parameters for the v8.1 pressure layer."""

    volume_stiffness_n_per_um2: float = 5000.0
    contact_stiffness_n_per_um3: float = 500000.0
    axial_control_stiffness_n_per_um: float = 1000.0
    pressure_drop_pa: float = 0.0
    pressure_transition_width_um: float = 0.20

    def __post_init__(self) -> None:
        if self.pressure_drop_pa < 0.0:
            raise ValueError("pressure_drop_pa must be non-negative")
        if self.pressure_transition_width_um <= 0.0:
            raise ValueError(
                "pressure_transition_width_um must be positive"
            )


@dataclass(frozen=True)
class PressureSweepResult:
    """One pressure-controlled state and its aperture observables."""

    pressure_drop_pa: float
    pressure_induced_tension_n_per_um: float
    pressure_drive_force_n: float
    volume_centroid_x_um: float
    peak_tension_n_per_um: float
    aperture_peak_tension_n_per_um: float
    aperture_mean_tension_n_per_um: float
    aperture_piezo1_proxy_probability: float
    solution: CellShellSolution


def laplace_equivalent_tension_n_per_um(
    *,
    pressure_drop_pa: float,
    effective_radius_um: float,
) -> float:
    """Map pressure to shell tension using ``delta_T = delta_p * R / 2``."""

    if pressure_drop_pa < 0.0:
        raise ValueError("pressure_drop_pa must be non-negative")
    if effective_radius_um <= 0.0:
        raise ValueError("effective_radius_um must be positive")
    pressure_n_per_um2 = pressure_drop_pa / 1000.0
    return float(
        0.5 * pressure_n_per_um2 * effective_radius_um
    )


class PressureLoadedCellShellModel(
    AxisymmetricQuasiStaticCellShellModel
):
    """Axisymmetric shell with a distributed external pressure potential."""

    parameters: PressureLoadedParameters

    def pressure_energy_and_gradient(
        self,
        state: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Return external pressure potential and its analytical gradient."""

        parameters = self.parameters
        pressure_drop_n_per_um2 = (
            parameters.pressure_drop_pa / 1000.0
        )
        if pressure_drop_n_per_um2 == 0.0:
            return 0.0, np.zeros_like(np.asarray(state, dtype=float))

        center, half_length, radii = self._unpack_state(state)
        coordinate = self.profile_coordinate
        coordinate_step = np.diff(coordinate)
        gauss_fraction = np.array(
            [
                0.5 * (1.0 - np.sqrt(3.0 / 5.0)),
                0.5,
                0.5 * (1.0 + np.sqrt(3.0 / 5.0)),
            ]
        )
        gauss_weight = np.array(
            [5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0]
        )
        interpolation = gauss_fraction[np.newaxis, :]
        left_basis = 1.0 - interpolation
        right_basis = interpolation
        coordinate_at_gauss = (
            coordinate[:-1, np.newaxis] * left_basis
            + coordinate[1:, np.newaxis] * right_basis
        )
        radius_at_gauss = (
            radii[:-1, np.newaxis] * left_basis
            + radii[1:, np.newaxis] * right_basis
        )
        x_at_gauss = (
            center + half_length * coordinate_at_gauss
        )
        integration_weight = (
            coordinate_step[:, np.newaxis]
            * gauss_weight[np.newaxis, :]
        )

        transition_width = (
            parameters.pressure_transition_width_um
        )
        left_chamber_fraction = expit(
            -x_at_gauss / transition_width
        )
        pressure = (
            pressure_drop_n_per_um2 * left_chamber_fraction
        )
        pressure_derivative_x = (
            -pressure_drop_n_per_um2
            / transition_width
            * left_chamber_fraction
            * (1.0 - left_chamber_fraction)
        )
        radius_squared = radius_at_gauss**2
        weighted_pressure_volume = (
            integration_weight * pressure * radius_squared
        )
        energy = float(
            np.pi
            * half_length
            * np.sum(weighted_pressure_volume)
        )

        gradient = np.zeros_like(np.asarray(state, dtype=float))
        gradient[0] = float(
            np.pi
            * half_length
            * np.sum(
                integration_weight
                * pressure_derivative_x
                * radius_squared
            )
        )
        gradient[1] = float(
            np.pi * np.sum(weighted_pressure_volume)
            + np.pi
            * half_length
            * np.sum(
                integration_weight
                * pressure_derivative_x
                * coordinate_at_gauss
                * radius_squared
            )
        )

        common_radius_derivative = (
            np.pi
            * half_length
            * integration_weight
            * pressure
            * 2.0
            * radius_at_gauss
        )
        radius_gradient = np.zeros_like(radii)
        radius_gradient[:-1] += np.sum(
            common_radius_derivative * left_basis,
            axis=1,
        )
        radius_gradient[1:] += np.sum(
            common_radius_derivative * right_basis,
            axis=1,
        )
        gradient[2:] = radius_gradient[1:-1]
        return energy, gradient

    def pressure_drive_force_n(
        self,
        state: np.ndarray,
    ) -> float:
        """Return the positive left-to-right force from the pressure field."""

        pressure_gradient = self.pressure_energy_and_gradient(
            state
        )[1]
        return float(-pressure_gradient[0])

    def energy_and_gradient(
        self,
        state: np.ndarray,
        *,
        target_x_um: float,
    ) -> tuple[float, np.ndarray]:
        """Add distributed pressure work to the passive shell energy."""

        passive_energy, passive_gradient = super().energy_and_gradient(
            state,
            target_x_um=target_x_um,
        )
        pressure_energy, pressure_gradient = (
            self.pressure_energy_and_gradient(state)
        )
        return (
            passive_energy + pressure_energy,
            passive_gradient + pressure_gradient,
        )

    def profile_state_from_solution(
        self,
        solution: CellShellSolution,
    ) -> np.ndarray:
        """Recover the meridional optimization state from a revolved mesh."""

        positions = solution.positions_um
        axial_min = float(np.min(positions[:, 0]))
        axial_max = float(np.max(positions[:, 0]))
        center = 0.5 * (axial_min + axial_max)
        half_length = 0.5 * (axial_max - axial_min)
        azimuth_count = self.parameters.azimuthal_node_count
        radii = np.array(
            [
                float(
                    np.linalg.norm(
                        positions[
                            1 + ring_index * azimuth_count,
                            1:3,
                        ]
                    )
                )
                for ring_index in range(
                    self.parameters.profile_node_count - 2
                )
            ]
        )
        return np.concatenate(
            (
                np.array([center, half_length]),
                radii,
            )
        )


def _sweep_result(
    model: PressureLoadedCellShellModel,
    solution: CellShellSolution,
) -> PressureSweepResult:
    record = solution_record(
        solution,
        model.aperture,
        model.parameters,
    )
    state = model.profile_state_from_solution(solution)
    return PressureSweepResult(
        pressure_drop_pa=model.parameters.pressure_drop_pa,
        pressure_induced_tension_n_per_um=0.0,
        pressure_drive_force_n=model.pressure_drive_force_n(state),
        volume_centroid_x_um=float(record["centroid_x_um"]),
        peak_tension_n_per_um=float(
            record["peak_tension_nN_per_um"]
        ),
        aperture_peak_tension_n_per_um=float(
            record["aperture_peak_tension_nN_per_um"]
        ),
        aperture_mean_tension_n_per_um=float(
            record["aperture_mean_tension_nN_per_um"]
        ),
        aperture_piezo1_proxy_probability=float(
            record[
                "aperture_peak_piezo1_proxy_probability"
            ]
        ),
        solution=solution,
    )


def solve_distributed_pressure_sweep_experimental(
    parameters: PressureLoadedParameters,
    aperture: RoundedAperture,
    *,
    pressure_drops_pa: list[float] | np.ndarray,
    target_x_um: float = 0.0,
    max_iterations: int = 2600,
) -> list[PressureSweepResult]:
    """Experimental static pressure-potential continuation.

    This path is retained for gradient diagnostics only.  At target tensions,
    it forms a non-physical thin tether because it lacks Stokes/viscous
    dynamics and therefore must not be used for publication outputs.
    """

    pressure_values = np.asarray(pressure_drops_pa, dtype=float)
    if (
        pressure_values.ndim != 1
        or len(pressure_values) == 0
        or np.any(pressure_values < 0.0)
        or np.any(np.diff(pressure_values) < 0.0)
    ):
        raise ValueError(
            "pressure_drops_pa must be a non-negative increasing sequence"
        )
    if abs(float(pressure_values[0])) > 1.0e-12:
        raise ValueError(
            "pressure sweep must start at 0 Pa for continuation"
        )

    initialization_parameters = replace(
        parameters,
        pressure_drop_pa=0.0,
        contact_stiffness_n_per_um3=min(
            parameters.contact_stiffness_n_per_um3,
            20000.0,
        ),
    )
    initialization_model = PressureLoadedCellShellModel(
        initialization_parameters,
        aperture,
    )
    if abs(target_x_um) <= 1.0e-12:
        initialization_solution = (
            initialization_model.solve_symmetric_transition(
                max_iterations=max_iterations
            )
        )
    else:
        initialization_solution = initialization_model.solve(
            target_x_um=target_x_um,
            initial_state=initialization_model.initial_state(
                target_x_um
            ),
            max_iterations=max_iterations,
        )
    state = initialization_model.profile_state_from_solution(
        initialization_solution
    )
    unloaded_parameters = replace(
        parameters,
        pressure_drop_pa=0.0,
    )
    unloaded_model = PressureLoadedCellShellModel(
        unloaded_parameters,
        aperture,
    )
    unloaded_solution = unloaded_model.solve(
        target_x_um=target_x_um,
        initial_state=state,
        max_iterations=max_iterations,
    )
    state = unloaded_model.profile_state_from_solution(
        unloaded_solution
    )
    results = [
        _sweep_result(unloaded_model, unloaded_solution)
    ]

    for pressure_drop in pressure_values[1:]:
        loaded_parameters = replace(
            parameters,
            pressure_drop_pa=float(pressure_drop),
        )
        loaded_model = PressureLoadedCellShellModel(
            loaded_parameters,
            aperture,
        )
        loaded_solution = loaded_model.solve(
            target_x_um=target_x_um,
            initial_state=state,
            max_iterations=max_iterations,
        )
        results.append(
            _sweep_result(loaded_model, loaded_solution)
        )
        state = loaded_model.profile_state_from_solution(
            loaded_solution
        )
    return results


def _laplace_loaded_solution(
    unloaded_solution: CellShellSolution,
    parameters: PressureLoadedParameters,
    *,
    pressure_drop_pa: float,
) -> tuple[CellShellSolution, float]:
    """Add the Laplace-equivalent load to a verified passive morphology."""

    effective_radius_um = 0.5 * parameters.cell_diameter_um
    tension_increment = laplace_equivalent_tension_n_per_um(
        pressure_drop_pa=pressure_drop_pa,
        effective_radius_um=effective_radius_um,
    )
    face_tension = (
        unloaded_solution.face_tension_n_per_um
        + tension_increment
    )
    vertex_tension = (
        unloaded_solution.vertex_tension_n_per_um
        + tension_increment
    )
    vertex_probability = piezo1_open_probability(
        vertex_tension,
        half_activation_tension_n_per_um=(
            parameters.piezo1_half_activation_tension_n_per_um
        ),
        slope_n_per_um=parameters.piezo1_activation_slope_n_per_um,
    )
    return (
        replace(
            unloaded_solution,
            face_tension_n_per_um=face_tension,
            vertex_tension_n_per_um=vertex_tension,
            vertex_piezo1_open_probability=vertex_probability,
        ),
        tension_increment,
    )


def _laplace_sweep_result(
    unloaded_solution: CellShellSolution,
    parameters: PressureLoadedParameters,
    aperture: RoundedAperture,
    *,
    pressure_drop_pa: float,
) -> PressureSweepResult:
    """Create one Laplace-calibrated result on the common v8 morphology."""

    loaded_solution, tension_increment = _laplace_loaded_solution(
        unloaded_solution,
        parameters,
        pressure_drop_pa=pressure_drop_pa,
    )
    record = solution_record(
        loaded_solution,
        aperture,
        parameters,
    )
    pressure_n_per_um2 = pressure_drop_pa / 1000.0
    projected_area_um2 = np.pi * (
        0.5 * parameters.cell_diameter_um
    ) ** 2
    return PressureSweepResult(
        pressure_drop_pa=float(pressure_drop_pa),
        pressure_induced_tension_n_per_um=tension_increment,
        pressure_drive_force_n=float(
            pressure_n_per_um2 * projected_area_um2
        ),
        volume_centroid_x_um=float(record["centroid_x_um"]),
        peak_tension_n_per_um=float(
            record["peak_tension_nN_per_um"]
        ),
        aperture_peak_tension_n_per_um=float(
            record["aperture_peak_tension_nN_per_um"]
        ),
        aperture_mean_tension_n_per_um=float(
            record["aperture_mean_tension_nN_per_um"]
        ),
        aperture_piezo1_proxy_probability=float(
            record[
                "aperture_peak_piezo1_proxy_probability"
            ]
        ),
        solution=loaded_solution,
    )


def solve_pressure_sweep(
    parameters: PressureLoadedParameters,
    aperture: RoundedAperture,
    *,
    pressure_drops_pa: list[float] | np.ndarray,
    target_x_um: float = 0.0,
    max_iterations: int = 2600,
) -> list[PressureSweepResult]:
    """Evaluate a Laplace-equivalent load sweep on one stable morphology."""

    pressure_values = np.asarray(pressure_drops_pa, dtype=float)
    if (
        pressure_values.ndim != 1
        or len(pressure_values) == 0
        or np.any(pressure_values < 0.0)
        or np.any(np.diff(pressure_values) < 0.0)
    ):
        raise ValueError(
            "pressure_drops_pa must be a non-negative increasing sequence"
        )
    if abs(float(pressure_values[0])) > 1.0e-12:
        raise ValueError(
            "pressure sweep must start at 0 Pa for calibration"
        )

    initialization_parameters = replace(
        parameters,
        pressure_drop_pa=0.0,
        contact_stiffness_n_per_um3=min(
            parameters.contact_stiffness_n_per_um3,
            20000.0,
        ),
    )
    initialization_model = PressureLoadedCellShellModel(
        initialization_parameters,
        aperture,
    )
    if abs(target_x_um) <= 1.0e-12:
        initialization_solution = (
            initialization_model.solve_symmetric_transition(
                max_iterations=max_iterations
            )
        )
    else:
        initialization_solution = initialization_model.solve(
            target_x_um=target_x_um,
            initial_state=initialization_model.initial_state(
                target_x_um
            ),
            max_iterations=max_iterations,
        )
    state = initialization_model.profile_state_from_solution(
        initialization_solution
    )
    unloaded_model = PressureLoadedCellShellModel(
        replace(parameters, pressure_drop_pa=0.0),
        aperture,
    )
    unloaded_solution = unloaded_model.solve(
        target_x_um=target_x_um,
        initial_state=state,
        max_iterations=max_iterations,
    )
    return [
        _laplace_sweep_result(
            unloaded_solution,
            parameters,
            aperture,
            pressure_drop_pa=float(pressure_drop),
        )
        for pressure_drop in pressure_values
    ]


def estimate_pressure_window_pa(
    results: list[PressureSweepResult],
    *,
    lower_tension_n_per_um: float = 0.7,
    upper_tension_n_per_um: float = 1.4,
) -> tuple[float, float]:
    """Interpolate the pressure range producing the requested tension band."""

    pressure = np.array(
        [result.pressure_drop_pa for result in results]
    )
    aperture_tension = np.array(
        [
            result.aperture_peak_tension_n_per_um
            for result in results
        ]
    )
    if np.any(np.diff(aperture_tension) < -1.0e-8):
        raise ValueError(
            "aperture tension must be monotonic for threshold interpolation"
        )
    if (
        lower_tension_n_per_um < aperture_tension[0]
        or upper_tension_n_per_um > aperture_tension[-1]
    ):
        raise ValueError("pressure sweep does not bracket the target band")
    return (
        float(
            np.interp(
                lower_tension_n_per_um,
                aperture_tension,
                pressure,
            )
        ),
        float(
            np.interp(
                upper_tension_n_per_um,
                aperture_tension,
                pressure,
            )
        ),
    )


def pressure_sweep_record(
    result: PressureSweepResult,
) -> dict[str, float | int | bool]:
    """Return one flat, unit-labelled pressure-sweep record."""

    solution = result.solution
    return {
        "pressure_drop_Pa": result.pressure_drop_pa,
        "pressure_induced_tension_nN_per_um": (
            result.pressure_induced_tension_n_per_um
        ),
        "pressure_drive_force_nN": result.pressure_drive_force_n,
        "volume_centroid_x_um": result.volume_centroid_x_um,
        "whole_cell_peak_tension_nN_per_um": (
            result.peak_tension_n_per_um
        ),
        "aperture_peak_tension_nN_per_um": (
            result.aperture_peak_tension_n_per_um
        ),
        "aperture_mean_tension_nN_per_um": (
            result.aperture_mean_tension_n_per_um
        ),
        "aperture_piezo1_proxy_probability": (
            result.aperture_piezo1_proxy_probability
        ),
        "internal_pressure_Pa": (
            1000.0 * solution.internal_pressure_n_per_um2
        ),
        "stabilizing_reaction_force_nN": (
            solution.axial_reaction_force_n
        ),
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
        "converged": solution.converged,
        "iterations": solution.iterations,
        "gradient_inf_norm_nN": solution.gradient_inf_norm_n,
    }


def write_pressure_study_outputs(
    results: list[PressureSweepResult],
    parameters: PressureLoadedParameters,
    aperture: RoundedAperture,
    output_prefix: Path,
) -> tuple[Path, Path, Path]:
    """Write pressure summaries, complete states, and parameter provenance."""

    if not results:
        raise ValueError("results must not be empty")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    records = [pressure_sweep_record(result) for result in results]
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
            [result.pressure_drop_pa for result in results]
        ),
        positions_um=np.stack(
            [result.solution.positions_um for result in results]
        ),
        faces=results[0].solution.faces,
        face_area_ratio=np.stack(
            [
                result.solution.face_area_ratio
                for result in results
            ]
        ),
        face_tension_nN_per_um=np.stack(
            [
                result.solution.face_tension_n_per_um
                for result in results
            ]
        ),
        vertex_tension_nN_per_um=np.stack(
            [
                result.solution.vertex_tension_n_per_um
                for result in results
            ]
        ),
        vertex_piezo1_proxy_probability=np.stack(
            [
                result.solution.vertex_piezo1_open_probability
                for result in results
            ]
        ),
    )

    lower_pressure, upper_pressure = estimate_pressure_window_pa(
        results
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
        for descriptor in fields(aperture)
    )
    parameter_rows.extend(
        (
            (
                "derived.pressure_for_0.7_nN_per_um_Pa",
                lower_pressure,
            ),
            (
                "derived.pressure_for_1.4_nN_per_um_Pa",
                upper_pressure,
            ),
            (
                "loading.interpretation",
                "Young-Laplace-equivalent tension calibration on fixed "
                "verified morphology; not Stokes BEM",
            ),
            (
                "loading.effective_radius_um",
                0.5 * parameters.cell_diameter_um,
            ),
            (
                "loading.experimental_directional_potential_status",
                "excluded from publication path after thin-tether "
                "visual-quality failure",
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


def run_default_pressure_study(
    *,
    output_directory: Path,
    max_iterations: int = 3200,
) -> tuple[
    list[PressureSweepResult],
    tuple[Path, Path, Path],
]:
    """Run and save the default 0--700 Pa v8.1 calibration study."""

    parameters = PressureLoadedParameters()
    aperture = RoundedAperture(2.4, 1.0, 0.5)
    pressure_values = np.arange(0.0, 700.0 + 25.0, 25.0)
    results = solve_pressure_sweep(
        parameters,
        aperture,
        pressure_drops_pa=pressure_values,
        target_x_um=0.0,
        max_iterations=max_iterations,
    )
    if not all(result.solution.converged for result in results):
        raise RuntimeError("one or more pressure states did not converge")
    if max(
        abs(result.solution.volume_error_fraction)
        for result in results
    ) > 5.0e-4:
        raise RuntimeError("volume conservation check failed")
    if max(
        result.solution.maximum_contact_penetration_um
        for result in results
    ) > 0.03:
        raise RuntimeError("rigid-aperture contact check failed")
    output_prefix = (
        output_directory / "v8_1_pressure_loaded_cell_shell"
    )
    paths = write_pressure_study_outputs(
        results,
        parameters,
        aperture,
        output_prefix,
    )
    return results, paths


def main() -> None:
    """Run the numerical v8.1 pressure scan and save its evidence files."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the v8.1 Laplace-equivalent pressure calibration."
        )
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3200,
    )
    arguments = parser.parse_args()
    results, paths = run_default_pressure_study(
        output_directory=arguments.output_directory.resolve(),
        max_iterations=arguments.max_iterations,
    )
    lower_pressure, upper_pressure = estimate_pressure_window_pa(
        results
    )
    print("Generated:")
    for path in paths:
        print(path)
    print(
        "Target aperture-tension window 0.7-1.4 nN/um occurs at "
        f"approximately {lower_pressure:.0f}-{upper_pressure:.0f} Pa."
    )
    print(
        "Maximum volume error = "
        f"{max(abs(r.solution.volume_error_fraction) for r in results):.3%}; "
        "maximum contact penetration = "
        f"{max(r.solution.maximum_contact_penetration_um for r in results):.4f} um."
    )


if __name__ == "__main__":
    main()
