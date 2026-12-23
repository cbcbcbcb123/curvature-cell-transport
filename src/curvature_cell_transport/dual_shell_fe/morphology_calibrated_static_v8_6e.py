#!/usr/bin/env python3
"""v8.6e morphology-calibrated phase-resolved static dual-shell model.

v8.6d used a nearly spherical nuclear reference.  Figure 4E reconstructions
instead show elongated nuclei with lower sphericity.  v8.6e retains the same
mechanical energy, pressure loading, channel definitions, and explicit
cytoplasmic force-transfer network, while calibrating only the stress-free
nuclear capsule cross-section against relaxed shape endpoints.

The negative Gaussian-curvature fraction is reported as held-out validation;
it is not forced into the fit by weakening bending or mesh regularization.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import fields
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from nuclear_morphology_v8_6e import (
    NuclearMorphologyMetrics,
    aggregate_calibration_score,
    default_experimental_morphology_targets,
    measure_nuclear_morphology,
)
from phase_resolved_br_sr_v8_6d import (
    build_phase_contrasts,
    build_phase_resolved_geometry,
    default_phase_resolved_channels,
    phase_resolved_state_record,
    solve_phase_resolved_study,
)
from vertexwise_dual_shell_v8_6 import (
    VertexwiseDualShellModel,
    VertexwiseDualShellParameters,
    VertexwiseDualShellState,
)


CALIBRATED_NUCLEAR_CROSS_SECTION_RADIUS_UM = 1.57
QUICK_CALIBRATION_RADII_UM = (1.50, 1.57, 1.70)


def default_morphology_calibrated_parameters(
    quick: bool = False,
    nuclear_cross_section_radius_um: float = (
        CALIBRATED_NUCLEAR_CROSS_SECTION_RADIUS_UM
    ),
) -> VertexwiseDualShellParameters:
    """Return v8.6d mechanics with the calibrated nuclear reference shape."""

    keyword_arguments: dict[str, float | int] = {
        "nuclear_cross_section_radius_um": (
            nuclear_cross_section_radius_um
        ),
    }
    if quick:
        keyword_arguments.update(
            profile_node_count=13,
            azimuthal_node_count=12,
            optimizer_max_iterations=700,
        )
    return VertexwiseDualShellParameters(**keyword_arguments)


def state_morphology(
    state: VertexwiseDualShellState,
) -> NuclearMorphologyMetrics:
    """Measure the relaxed nuclear shell of one state."""

    return measure_nuclear_morphology(
        state.nuclear_positions_um,
        state.geometry.faces,
    )


def morphology_calibrated_state_record(
    state: VertexwiseDualShellState,
) -> dict[str, float | int | str | bool]:
    """Combine v8.6d mechanics with v8.6e morphology observables."""

    record = phase_resolved_state_record(state)
    record.update(state_morphology(state).as_record())
    return record


def run_quick_relaxed_calibration_sweep(
    candidate_radii_um: Sequence[float] = QUICK_CALIBRATION_RADII_UM,
    pressure_drop_pa: float = 636.0,
) -> list[dict[str, float | bool]]:
    """Compare candidate reference radii after full HMC BR/SR relaxation."""

    if not candidate_radii_um:
        raise ValueError("candidate_radii_um must not be empty")
    if any(radius <= 0.0 for radius in candidate_radii_um):
        raise ValueError("candidate radii must be positive")
    if pressure_drop_pa < 0.0:
        raise ValueError("pressure_drop_pa must be non-negative")

    hmc_channels = default_phase_resolved_channels()[:2]
    records: list[dict[str, float | bool]] = []
    for radius_um in candidate_radii_um:
        parameters = default_morphology_calibrated_parameters(
            quick=True,
            nuclear_cross_section_radius_um=float(radius_um),
        )
        loaded_states: list[VertexwiseDualShellState] = []
        for channel in hmc_channels:
            geometry = build_phase_resolved_geometry(
                channel,
                parameters,
            )
            model = VertexwiseDualShellModel(geometry, parameters)
            continuation_state: np.ndarray | None = None
            final_state: VertexwiseDualShellState | None = None
            for pressure in (0.0, pressure_drop_pa):
                final_state = model.solve(
                    pressure_drop_pa=float(pressure),
                    initial_state=continuation_state,
                )
                continuation_state = model.pack(
                    final_state.outer_positions_um,
                    final_state.nuclear_positions_um,
                )
            if final_state is None:
                raise RuntimeError("calibration continuation produced no state")
            loaded_states.append(final_state)

        morphology = [state_morphology(state) for state in loaded_states]
        score, details = aggregate_calibration_score(morphology)
        records.append(
            {
                "nuclear_cross_section_radius_um": float(radius_um),
                "pressure_drop_pa": float(pressure_drop_pa),
                "calibration_score_half_iqr_rms": score,
                **details,
                "median_convexity_ratio": float(
                    np.median(
                        [value.convexity_ratio for value in morphology]
                    )
                ),
                "median_negative_gaussian_area_fraction": float(
                    np.median(
                        [
                            value.negative_gaussian_area_fraction
                            for value in morphology
                        ]
                    )
                ),
                "all_states_converged": all(
                    state.optimizer_converged for state in loaded_states
                ),
                "maximum_gradient_inf_norm_n": max(
                    state.gradient_inf_norm_n for state in loaded_states
                ),
                "maximum_wall_penetration_um": max(
                    state.maximum_wall_penetration_um
                    for state in loaded_states
                ),
            }
        )
    return records


def selected_calibration_radius_um(
    calibration_records: Sequence[dict[str, float | bool]],
) -> float:
    """Return the radius with the smallest primary-endpoint score."""

    if not calibration_records:
        raise ValueError("calibration_records must not be empty")
    valid_records = [
        record
        for record in calibration_records
        if bool(record["all_states_converged"])
    ]
    if not valid_records:
        raise ValueError("no converged calibration candidate is available")
    selected = min(
        valid_records,
        key=lambda record: float(
            record["calibration_score_half_iqr_rms"]
        ),
    )
    return float(selected["nuclear_cross_section_radius_um"])


def _write_csv_records(
    path: Path,
    records: Sequence[dict[str, object]],
) -> None:
    if not records:
        raise ValueError(f"cannot write an empty CSV: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_morphology_calibrated_results(
    states: Iterable[VertexwiseDualShellState],
    parameters: VertexwiseDualShellParameters,
    output_directory: Path,
    calibration_records: Sequence[
        dict[str, float | bool]
    ] | None = None,
) -> None:
    """Save v8.6e mechanics, morphology, targets, and full states."""

    output_directory.mkdir(parents=True, exist_ok=True)
    state_list = list(states)
    if not state_list:
        raise ValueError("states must not be empty")
    records = [
        morphology_calibrated_state_record(state)
        for state in state_list
    ]
    contrasts = build_phase_contrasts(records)

    _write_csv_records(
        output_directory
        / "v8_6e_morphology_calibrated_static_summary.csv",
        records,
    )
    _write_csv_records(
        output_directory
        / "v8_6e_morphology_calibrated_static_contrasts.csv",
        contrasts,
    )
    if calibration_records is not None:
        _write_csv_records(
            output_directory
            / "v8_6e_morphology_calibration_sweep.csv",
            list(calibration_records),
        )

    target_records = [
        {
            "metric": target.metric,
            "sample_count": target.sample_count,
            "q25": target.q25,
            "median": target.median,
            "q75": target.q75,
            "units": target.units,
            "role": target.role,
            "source": target.source,
        }
        for target in default_experimental_morphology_targets()
    ]
    _write_csv_records(
        output_directory
        / "v8_6e_experimental_morphology_targets.csv",
        target_records,
    )

    parameter_path = (
        output_directory
        / "v8_6e_morphology_calibrated_static_parameters.csv"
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
        writer.writerow(
            (
                "morphology_calibration_endpoints",
                "relaxed sphericity and elongation ratio",
            )
        )
        writer.writerow(
            (
                "morphology_held_out_endpoints",
                "convexity ratio and negative Gaussian area fraction",
            )
        )
        writer.writerow(
            (
                "surface_area_boundary",
                "experimental area lacks absolute XY calibration and "
                "is not fitted to model um^2",
            )
        )
        writer.writerow(
            (
                "stress_inference_boundary",
                "morphology constrains forward-model parameters but does "
                "not uniquely invert absolute nuclear stress",
            )
        )

    arrays: dict[str, np.ndarray] = {}
    for index, state in enumerate(state_list):
        group = state.geometry.channel.name.replace("-", "_")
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
        / "v8_6e_morphology_calibrated_static_states.npz",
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
        help="Use the 13 x 12 verification mesh for the main study.",
    )
    parser.add_argument(
        "--run-calibration-sweep",
        action="store_true",
        help="Recompute the three-candidate quick relaxed calibration.",
    )
    parser.add_argument(
        "--nuclear-cross-section-radius-um",
        type=float,
        default=CALIBRATED_NUCLEAR_CROSS_SECTION_RADIUS_UM,
    )
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    calibration_records = None
    if arguments.run_calibration_sweep:
        calibration_records = run_quick_relaxed_calibration_sweep()
        selected_radius = selected_calibration_radius_um(
            calibration_records
        )
        if not np.isclose(
            selected_radius,
            arguments.nuclear_cross_section_radius_um,
            atol=1.0e-12,
            rtol=0.0,
        ):
            raise RuntimeError(
                "requested radius does not match relaxed calibration: "
                f"{arguments.nuclear_cross_section_radius_um:g} vs "
                f"{selected_radius:g} um"
            )

    parameters = default_morphology_calibrated_parameters(
        quick=arguments.quick,
        nuclear_cross_section_radius_um=(
            arguments.nuclear_cross_section_radius_um
        ),
    )
    states = solve_phase_resolved_study(
        parameters,
        arguments.pressures_pa,
    )
    save_morphology_calibrated_results(
        states,
        parameters,
        arguments.output_directory,
        calibration_records=calibration_records,
    )
    for state in states:
        record = morphology_calibrated_state_record(state)
        print(
            f"{record['group']:7s} "
            f"{record['pressure_drop_pa']:7.1f} Pa | "
            "shape(sphericity/elongation/K- area)="
            f"{record['nuclear_sphericity']:.3f}/"
            f"{record['nuclear_elongation_ratio']:.3f}/"
            f"{record['nuclear_negative_gaussian_area_fraction']:.3f} | "
            "Tnuc(P95/peak)="
            f"{record['nuclear_local_zone_p95_resultant_n_per_um']:.3f}/"
            f"{record['nuclear_local_zone_peak_resultant_n_per_um']:.3f} "
            "nN/um"
        )


if __name__ == "__main__":
    main()
