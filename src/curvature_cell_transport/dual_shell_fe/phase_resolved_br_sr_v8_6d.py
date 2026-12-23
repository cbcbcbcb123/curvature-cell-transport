#!/usr/bin/env python3
"""v8.6d phase-resolved BR/SR dual-shell relaxation.

This module places the same v8.6 cell--nucleus dual-shell model at two
longitudinal phases of each sinusoidal channel:

* BR: the local maximum-curvature bend (phase = 1/4 period);
* SR: the locally straight inflection segment (phase = 0).

The four primary groups are HMC-BR, HMC-SR, LMC-BR, and LMC-SR, matching the
grouping used in manuscript Figure 4.  Material parameters, shell topology,
pressure loading, and explicit cytoplasmic links are unchanged from v8.6.

The primary mechanical endpoints are the local nuclear-envelope/lamina
resultant P95 and peak, plus the effective graph-Laplacian nuclear bending
penalty.  No Piezo1 or cPLA2 probability law is applied here.  cPLA2
recruitment and nuclear Ca2+ are experimental validation observables rather
than imposed model outputs.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from continuous_channel_nested_shell_v8_4 import (
    SinusoidalMicrochannel,
)
from vertexwise_dual_shell_v8_6 import (
    VertexwiseDualShellGeometry,
    VertexwiseDualShellModel,
    VertexwiseDualShellParameters,
    VertexwiseDualShellState,
    build_vertexwise_dual_shell_geometry,
)


@dataclass(frozen=True)
class PhaseResolvedSinusoidalMicrochannel(SinusoidalMicrochannel):
    """A sinusoidal channel whose local origin is an explicit phase."""

    source_channel_name: str = ""
    analysis_region: str = "BR"
    centre_phase_fraction: float = 0.25

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.source_channel_name:
            raise ValueError("source_channel_name must not be empty")
        if self.analysis_region not in {"BR", "SR"}:
            raise ValueError("analysis_region must be BR or SR")
        if not 0.0 <= self.centre_phase_fraction < 1.0:
            raise ValueError("centre_phase_fraction must lie in [0, 1)")

    @property
    def maximum_curvature_parameter_um(self) -> float:
        """Return the selected local-origin parameter.

        The inherited coordinate map is written around a property with this
        historical name.  In v8.6d it is deliberately the selected BR or SR
        phase, not necessarily the global maximum-curvature parameter.
        """

        return float(self.centre_phase_fraction * self.period_um)

    @property
    def signed_maximum_curvature_per_um(self) -> float:
        """Return signed curvature at the selected local origin."""

        parameter = np.asarray(
            [self.maximum_curvature_parameter_um],
            dtype=float,
        )
        return float(self.signed_curvature(parameter)[0])

    @property
    def maximum_curvature_magnitude_per_um(self) -> float:
        """Return curvature magnitude at the selected local origin."""

        return abs(self.signed_maximum_curvature_per_um)

    @property
    def source_peak_curvature_magnitude_per_um(self) -> float:
        """Return the parent sinusoid's theoretical peak curvature."""

        return float(
            self.amplitude_um * self.angular_frequency_per_um**2
        )


def default_phase_resolved_channels(
) -> tuple[PhaseResolvedSinusoidalMicrochannel, ...]:
    """Return manuscript-matched HMC/LMC BR/SR channel positions."""

    definitions = (
        ("HMC", 50.0, 100.0),
        ("LMC", 100.0, 200.0),
    )
    channels: list[PhaseResolvedSinusoidalMicrochannel] = []
    for source_name, amplitude_um, period_um in definitions:
        for region, phase_fraction in (("BR", 0.25), ("SR", 0.0)):
            channels.append(
                PhaseResolvedSinusoidalMicrochannel(
                    name=f"{source_name}-{region}",
                    amplitude_um=amplitude_um,
                    period_um=period_um,
                    source_channel_name=source_name,
                    analysis_region=region,
                    centre_phase_fraction=phase_fraction,
                )
            )
    return tuple(channels)


def build_phase_resolved_geometry(
    channel: PhaseResolvedSinusoidalMicrochannel,
    parameters: VertexwiseDualShellParameters,
) -> VertexwiseDualShellGeometry:
    """Build v8.6 geometry with a rigidly tangent-aligned nucleus.

    The base v8.6 maximum-curvature origin has a horizontal centreline tangent,
    so its straight nuclear reference is already aligned.  At an SR inflection
    the centreline tangent is rotated in the world frame.  Applying the same
    *rigid* rotation to the nuclear reference and cytoplasmic rest vectors
    removes an artificial orientation mismatch without applying the nonlinear
    tubular map to the nucleus.
    """

    geometry = build_vertexwise_dual_shell_geometry(
        channel,
        parameters,
    )
    centre_parameter = np.asarray(
        [channel.maximum_curvature_parameter_um],
        dtype=float,
    )
    centre_derivative = float(
        channel._first_derivative(centre_parameter)[0]
    )
    tangent_norm = float(np.sqrt(1.0 + centre_derivative**2))
    tangent = np.asarray(
        [1.0 / tangent_norm, centre_derivative / tangent_norm, 0.0],
        dtype=float,
    )
    normal = np.asarray(
        [-centre_derivative / tangent_norm, 1.0 / tangent_norm, 0.0],
        dtype=float,
    )
    vertical = np.asarray([0.0, 0.0, 1.0], dtype=float)
    rotation = np.column_stack((tangent, normal, vertical))
    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1.0e-8,
        rtol=0.0,
    ):
        raise RuntimeError("phase-resolved centre frame is not orthonormal")

    rotated_nuclear_reference = (
        geometry.reference_nuclear_positions_um @ rotation.T
    )
    rotated_link_rest_vectors = (
        geometry.link_rest_vectors_um @ rotation.T
    )
    return replace(
        geometry,
        reference_nuclear_positions_um=rotated_nuclear_reference,
        initial_nuclear_positions_um=(
            rotated_nuclear_reference.copy()
        ),
        link_rest_vectors_um=rotated_link_rest_vectors,
    )


def _cell_span_curvature_metrics(
    state: VertexwiseDualShellState,
) -> dict[str, float]:
    channel = state.geometry.channel
    reference_station = (
        state.geometry.reference_outer_positions_um[:, 0]
    )
    parameter = channel._parameter_from_signed_arclength(
        reference_station
    )
    curvature = np.abs(channel.signed_curvature(parameter))
    return {
        "cell_span_mean_abs_curvature_per_um": float(
            np.mean(curvature)
        ),
        "cell_span_max_abs_curvature_per_um": float(
            np.max(curvature)
        ),
    }


def phase_resolved_state_record(
    state: VertexwiseDualShellState,
) -> dict[str, float | int | str | bool]:
    """Flatten one BR/SR state without imposing a biochemical map."""

    channel = state.geometry.channel
    if not isinstance(channel, PhaseResolvedSinusoidalMicrochannel):
        raise TypeError(
            "state channel must be PhaseResolvedSinusoidalMicrochannel"
        )
    record: dict[str, float | int | str | bool] = {
        "group": channel.name,
        "source_channel": channel.source_channel_name,
        "analysis_region": channel.analysis_region,
        "centre_phase_fraction": channel.centre_phase_fraction,
        "centre_curvature_per_um": (
            channel.maximum_curvature_magnitude_per_um
        ),
        "source_peak_curvature_per_um": (
            channel.source_peak_curvature_magnitude_per_um
        ),
        "pressure_drop_pa": state.pressure_drop_pa,
        "pressure_equivalent_tension_n_per_um": (
            state.pressure_equivalent_tension_n_per_um
        ),
        "vertex_count_per_shell": (
            state.geometry.vertex_count_per_shell
        ),
        "total_degrees_of_freedom": (
            state.geometry.total_degree_of_freedom_count
        ),
        "nucleus_directly_curved_mapped": (
            state.geometry.nucleus_is_directly_curved_mapped
        ),
        "optimizer_converged": state.optimizer_converged,
        "optimizer_iterations": state.optimizer_iterations,
        "optimizer_message": state.optimizer_message,
        "gradient_inf_norm_n": state.gradient_inf_norm_n,
        "energy_drop_n_um": state.energy_drop_n_um,
        "total_energy_n_um": state.energy.total_n_um,
        "nuclear_surface_energy_n_um": (
            state.energy.nuclear_surface_n_um
        ),
        "nuclear_bending_penalty_n_um": (
            state.energy.nuclear_bending_n_um
        ),
        "outer_volume_error_fraction": (
            state.outer_volume_error_fraction
        ),
        "nuclear_volume_error_fraction": (
            state.nuclear_volume_error_fraction
        ),
        "maximum_wall_penetration_um": (
            state.maximum_wall_penetration_um
        ),
        "rms_link_extension_um": state.rms_link_extension_um,
        "maximum_link_force_n": state.maximum_link_force_n,
        "net_link_force_residual_n": (
            state.net_link_force_residual_n
        ),
        "outer_local_zone_peak_tension_n_per_um": (
            state.wall_zone_peak_outer_tension_n_per_um
        ),
        "outer_local_zone_mean_tension_n_per_um": (
            state.wall_zone_mean_outer_tension_n_per_um
        ),
        "nuclear_local_zone_peak_resultant_n_per_um": (
            state.wall_zone_peak_nuclear_resultant_n_per_um
        ),
        "nuclear_local_zone_area_weighted_mean_resultant_n_per_um": (
            state.wall_zone_area_weighted_mean_nuclear_resultant_n_per_um
        ),
        "nuclear_local_zone_p95_resultant_n_per_um": (
            state.wall_zone_p95_nuclear_resultant_n_per_um
        ),
        "nuclear_local_outer_inner_resultant_ratio": (
            state.nuclear_outer_inner_resultant_ratio
        ),
    }
    record.update(_cell_span_curvature_metrics(state))
    return record


PRIMARY_CONTRAST_PAIRS = (
    ("HMC-BR", "HMC-SR", "HMC_BR_vs_SR"),
    ("LMC-BR", "LMC-SR", "LMC_BR_vs_SR"),
    ("HMC-BR", "LMC-BR", "HMC_vs_LMC_at_BR"),
    ("HMC-SR", "LMC-SR", "HMC_vs_LMC_at_SR"),
)

CONTRAST_METRICS = (
    "nuclear_local_zone_area_weighted_mean_resultant_n_per_um",
    "nuclear_local_zone_p95_resultant_n_per_um",
    "nuclear_local_zone_peak_resultant_n_per_um",
    "nuclear_bending_penalty_n_um",
    "nuclear_surface_energy_n_um",
    "rms_link_extension_um",
    "maximum_link_force_n",
)


def build_phase_contrasts(
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, float | str]]:
    """Build BR/SR and HMC/LMC contrasts at each pressure."""

    lookup: dict[tuple[str, float], Mapping[str, object]] = {}
    pressures: set[float] = set()
    for record in records:
        group = str(record["group"])
        pressure = float(record["pressure_drop_pa"])
        key = (group, pressure)
        if key in lookup:
            raise ValueError(f"duplicate phase-resolved record: {key}")
        lookup[key] = record
        pressures.add(pressure)

    contrasts: list[dict[str, float | str]] = []
    for pressure in sorted(pressures):
        for numerator, denominator, label in PRIMARY_CONTRAST_PAIRS:
            numerator_key = (numerator, pressure)
            denominator_key = (denominator, pressure)
            if numerator_key not in lookup or denominator_key not in lookup:
                raise ValueError(
                    "phase-resolved records do not contain every "
                    f"required group at {pressure:g} Pa"
                )
            first = lookup[numerator_key]
            second = lookup[denominator_key]
            contrast: dict[str, float | str] = {
                "contrast": label,
                "numerator_group": numerator,
                "denominator_group": denominator,
                "pressure_drop_pa": pressure,
            }
            for metric in CONTRAST_METRICS:
                numerator_value = float(first[metric])
                denominator_value = float(second[metric])
                contrast[f"{metric}_difference"] = (
                    numerator_value - denominator_value
                )
                contrast[f"{metric}_ratio"] = (
                    numerator_value / denominator_value
                    if denominator_value != 0.0
                    else float("nan")
                )
            contrasts.append(contrast)
    return contrasts


def solve_phase_resolved_study(
    parameters: VertexwiseDualShellParameters,
    pressure_drops_pa: Iterable[float],
) -> list[VertexwiseDualShellState]:
    """Solve the four manuscript-matched BR/SR groups."""

    pressure_array = np.asarray(tuple(pressure_drops_pa), dtype=float)
    if pressure_array.ndim != 1 or pressure_array.size == 0:
        raise ValueError("pressure_drops_pa must be a non-empty sequence")
    if np.any(pressure_array < 0.0):
        raise ValueError("pressure_drops_pa must be non-negative")
    if np.any(np.diff(pressure_array) < 0.0):
        raise ValueError("pressure_drops_pa must be non-decreasing")

    states: list[VertexwiseDualShellState] = []
    for channel in default_phase_resolved_channels():
        geometry = build_phase_resolved_geometry(
            channel,
            parameters,
        )
        model = VertexwiseDualShellModel(geometry, parameters)
        continuation_state: np.ndarray | None = None
        for pressure_drop in pressure_array:
            state = model.solve(
                pressure_drop_pa=float(pressure_drop),
                initial_state=continuation_state,
            )
            states.append(state)
            continuation_state = model.pack(
                state.outer_positions_um,
                state.nuclear_positions_um,
            )
    return states


def save_phase_resolved_results(
    states: Iterable[VertexwiseDualShellState],
    parameters: VertexwiseDualShellParameters,
    output_directory: Path,
) -> None:
    """Save v8.6d summaries, QC fields, and full shell states."""

    output_directory.mkdir(parents=True, exist_ok=True)
    state_list = list(states)
    if not state_list:
        raise ValueError("states must not be empty")
    records = [
        phase_resolved_state_record(state) for state in state_list
    ]
    contrasts = build_phase_contrasts(records)

    summary_path = (
        output_directory
        / "v8_6d_phase_resolved_br_sr_summary.csv"
    )
    with summary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(records[0]),
        )
        writer.writeheader()
        writer.writerows(records)

    contrast_path = (
        output_directory
        / "v8_6d_phase_resolved_br_sr_contrasts.csv"
    )
    with contrast_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(contrasts[0]),
        )
        writer.writeheader()
        writer.writerows(contrasts)

    parameter_path = (
        output_directory
        / "v8_6d_phase_resolved_br_sr_parameters.csv"
    )
    with parameter_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("parameter", "value"))
        for field in fields(parameters):
            writer.writerow((field.name, getattr(parameters, field.name)))
        writer.writerow(("BR_phase_fraction", 0.25))
        writer.writerow(("SR_phase_fraction", 0.0))
        writer.writerow(
            (
                "BR_definition",
                "cell centre at sinusoidal maximum-curvature bend",
            )
        )
        writer.writerow(
            (
                "SR_definition",
                "cell centre at sinusoidal inflection segment",
            )
        )
        writer.writerow(
            (
                "nuclear_resultant_interpretation",
                "effective nuclear-envelope/lamina shell resultant",
            )
        )
        writer.writerow(
            (
                "nuclear_bending_interpretation",
                "graph-Laplacian regularization penalty; relative "
                "bending surrogate, not a calibrated Helfrich energy",
            )
        )
        writer.writerow(
            (
                "biochemical_interpretation",
                "no Piezo1 or cPLA2 probability mapping; compare "
                "mechanical endpoints with experimental recruitment "
                "and Ca2+ observables",
            )
        )

    arrays: dict[str, np.ndarray] = {}
    for index, state in enumerate(state_list):
        channel = state.geometry.channel
        group = channel.name.replace("-", "_")
        prefix = (
            f"{index:02d}_{group}_{state.pressure_drop_pa:.0f}Pa"
        )
        arrays[f"{prefix}_outer_positions_um"] = (
            state.outer_positions_um
        )
        arrays[f"{prefix}_nuclear_positions_um"] = (
            state.nuclear_positions_um
        )
        arrays[f"{prefix}_faces"] = state.geometry.faces
        arrays[f"{prefix}_outer_face_tension_n_per_um"] = (
            state.outer_face_tension_n_per_um
        )
        arrays[f"{prefix}_nuclear_face_resultant_n_per_um"] = (
            state.nuclear_face_resultant_n_per_um
        )
        arrays[f"{prefix}_outer_local_zone_mask"] = (
            state.outer_wall_zone_mask
        )
        arrays[f"{prefix}_nuclear_local_zone_mask"] = (
            state.nuclear_wall_zone_mask
        )
        arrays[f"{prefix}_nuclear_outer_arc_mask"] = (
            state.nuclear_outer_arc_mask
        )
        arrays[f"{prefix}_nuclear_inner_arc_mask"] = (
            state.nuclear_inner_arc_mask
        )
    np.savez_compressed(
        output_directory
        / "v8_6d_phase_resolved_br_sr_states.npz",
        **arrays,
    )


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--pressures-pa",
        type=float,
        nargs="+",
        default=(0.0, 307.0, 636.0),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a smaller 13 x 12 verification mesh.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    parameters = VertexwiseDualShellParameters()
    if arguments.quick:
        parameters = VertexwiseDualShellParameters(
            profile_node_count=13,
            azimuthal_node_count=12,
            optimizer_max_iterations=700,
        )
    states = solve_phase_resolved_study(
        parameters,
        arguments.pressures_pa,
    )
    save_phase_resolved_results(
        states,
        parameters,
        arguments.output_directory,
    )
    for state in states:
        record = phase_resolved_state_record(state)
        print(
            f"{record['group']:7s} "
            f"{record['pressure_drop_pa']:7.1f} Pa | "
            "Tnuc(mean/P95/peak)="
            f"{record['nuclear_local_zone_area_weighted_mean_resultant_n_per_um']:.3f}/"
            f"{record['nuclear_local_zone_p95_resultant_n_per_um']:.3f}/"
            f"{record['nuclear_local_zone_peak_resultant_n_per_um']:.3f} "
            "nN/um | "
            "Ebend="
            f"{record['nuclear_bending_penalty_n_um']:.5f} nN um"
        )


if __name__ == "__main__":
    main()
