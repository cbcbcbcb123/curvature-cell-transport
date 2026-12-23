#!/usr/bin/env python3
"""v8.7 continuous-curvature and static-perturbation dual-shell study.

This module extends the morphology-calibrated v8.6e mechanics without adding
new energy terms.  It performs two linked analyses:

1. a phase-resolved scan from the locally straight sinusoidal-channel segment
   (phase 0) to the maximum-curvature bend (phase 1/4 period);
2. transparent static parameter perturbations for effective Lamin A/C
   softening and Blebbistatin-mediated cortical relaxation.

The perturbations are mechanical scenarios, not calibrated drug doses.
Lamin A/C softening scales the effective nuclear surface and bending
coefficients while leaving numerical mesh regularization unchanged.
Blebbistatin has a fixed-load scenario that scales cortical prestress only,
plus conditional sensitivities in which the effective active load or the
cytoplasmic/cytoskeletal force-transfer coefficient is also reduced.  No
cPLA2, Ca2+, or Piezo1 probability law is imposed.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import spearmanr

from continuous_channel_nested_shell_v8_4 import (
    SinusoidalMicrochannel,
)
from morphology_calibrated_static_v8_6e import (
    default_morphology_calibrated_parameters,
    state_morphology,
)
from vertexwise_dual_shell_v8_6 import (
    VertexwiseDualShellGeometry,
    VertexwiseDualShellModel,
    VertexwiseDualShellParameters,
    VertexwiseDualShellState,
    build_vertexwise_dual_shell_geometry,
)


DEFAULT_NOMINAL_PRESSURE_PA = 636.0
DEFAULT_PHASE_COUNT = 7


@dataclass(frozen=True)
class ContinuousPhaseSinusoidalMicrochannel(SinusoidalMicrochannel):
    """A real sinusoidal channel sampled at one explicit local phase."""

    source_channel_name: str = ""
    centre_phase_fraction: float = 0.0
    target_curvature_fraction: float = 0.0
    phase_index: int = 0
    phase_count: int = DEFAULT_PHASE_COUNT

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.source_channel_name:
            raise ValueError("source_channel_name must not be empty")
        if not 0.0 <= self.centre_phase_fraction <= 0.25:
            raise ValueError(
                "centre_phase_fraction must lie on the [0, 0.25] "
                "straight-to-bend branch"
            )
        if not 0.0 <= self.target_curvature_fraction <= 1.0:
            raise ValueError(
                "target_curvature_fraction must lie in [0, 1]"
            )
        if self.phase_count < 2:
            raise ValueError("phase_count must be at least two")
        if not 0 <= self.phase_index < self.phase_count:
            raise ValueError("phase_index is outside phase_count")

    @property
    def maximum_curvature_parameter_um(self) -> float:
        """Return the selected local-origin parameter."""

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

    @property
    def analysis_region(self) -> str:
        """Return a human-readable endpoint/intermediate label."""

        if np.isclose(
            self.centre_phase_fraction,
            0.0,
            atol=1.0e-12,
            rtol=0.0,
        ):
            return "SR"
        if np.isclose(
            self.centre_phase_fraction,
            0.25,
            atol=1.0e-12,
            rtol=0.0,
        ):
            return "BR"
        return "transition"


@dataclass(frozen=True)
class StaticPerturbationScenario:
    """One auditable static mechanical perturbation."""

    name: str
    interpretation: str
    prediction_role: str
    nuclear_surface_modulus_factor: float = 1.0
    nuclear_bending_factor: float = 1.0
    cortical_prestress_factor: float = 1.0
    cytoplasmic_transfer_factor: float = 1.0
    effective_load_factor: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("scenario name must not be empty")
        if not self.interpretation:
            raise ValueError("scenario interpretation must not be empty")
        if not self.prediction_role:
            raise ValueError("prediction_role must not be empty")
        factors = (
            self.nuclear_surface_modulus_factor,
            self.nuclear_bending_factor,
            self.cortical_prestress_factor,
            self.cytoplasmic_transfer_factor,
            self.effective_load_factor,
        )
        if any(not 0.0 < factor <= 1.0 for factor in factors):
            raise ValueError("perturbation factors must lie in (0, 1]")

    @property
    def is_control(self) -> bool:
        """Return whether every mechanical factor is unchanged."""

        return bool(
            np.allclose(
                (
                    self.nuclear_surface_modulus_factor,
                    self.nuclear_bending_factor,
                    self.cortical_prestress_factor,
                    self.cytoplasmic_transfer_factor,
                    self.effective_load_factor,
                ),
                1.0,
                atol=0.0,
                rtol=0.0,
            )
        )

    def apply(
        self,
        parameters: VertexwiseDualShellParameters,
    ) -> VertexwiseDualShellParameters:
        """Apply physical factors while retaining numerical regularizers."""

        return replace(
            parameters,
            nuclear_effective_modulus_n_per_um=(
                parameters.nuclear_effective_modulus_n_per_um
                * self.nuclear_surface_modulus_factor
            ),
            nuclear_bending_regularization_n_um=(
                parameters.nuclear_bending_regularization_n_um
                * self.nuclear_bending_factor
            ),
            initial_cortical_tension_n_per_um=(
                parameters.initial_cortical_tension_n_per_um
                * self.cortical_prestress_factor
            ),
            cytoplasmic_link_stiffness_n_per_um=(
                parameters.cytoplasmic_link_stiffness_n_per_um
                * self.cytoplasmic_transfer_factor
            ),
            cytoplasmic_compression_stiffness_n_per_um=(
                parameters.cytoplasmic_compression_stiffness_n_per_um
                * self.cytoplasmic_transfer_factor
            ),
        )


@dataclass(frozen=True)
class StaticPerturbationState:
    """A relaxed state plus its nominal experimental condition."""

    scenario: StaticPerturbationScenario
    nominal_pressure_pa: float
    state: VertexwiseDualShellState
    initialization: str

    @property
    def effective_pressure_pa(self) -> float:
        return float(self.state.pressure_drop_pa)


def default_static_perturbation_scenarios(
) -> tuple[StaticPerturbationScenario, ...]:
    """Return control, primary perturbations, and one load sensitivity."""

    return (
        StaticPerturbationScenario(
            name="control",
            interpretation="unperturbed v8.6e calibrated mechanics",
            prediction_role="reference",
        ),
        StaticPerturbationScenario(
            name="lamin_ac_softened_50",
            interpretation=(
                "effective nuclear surface and bending coefficients "
                "both reduced to 50%; numerical mesh regularization fixed"
            ),
            prediction_role="primary Lamin A/C softening scenario",
            nuclear_surface_modulus_factor=0.50,
            nuclear_bending_factor=0.50,
        ),
        StaticPerturbationScenario(
            name="blebbistatin_cortical_40_fixed_load",
            interpretation=(
                "cortical prestress reduced to 40% while the prescribed "
                "effective pressure load remains fixed"
            ),
            prediction_role="primary fixed-load Blebbistatin scenario",
            cortical_prestress_factor=0.40,
        ),
        StaticPerturbationScenario(
            name="blebbistatin_cortical_40_load_60",
            interpretation=(
                "cortical prestress reduced to 40% and effective active "
                "load reduced to 60%"
            ),
            prediction_role=(
                "conditional Blebbistatin load-reduction sensitivity"
            ),
            cortical_prestress_factor=0.40,
            effective_load_factor=0.60,
        ),
        StaticPerturbationScenario(
            name="blebbistatin_cortical_40_transfer_20",
            interpretation=(
                "cortical prestress reduced to 40% and effective "
                "cytoplasmic/cytoskeletal force-transfer coefficients "
                "reduced to 20% at fixed prescribed load"
            ),
            prediction_role=(
                "conditional Blebbistatin force-transfer sensitivity"
            ),
            cortical_prestress_factor=0.40,
            cytoplasmic_transfer_factor=0.20,
        ),
    )


def default_continuous_phase_channels(
    phase_count: int = DEFAULT_PHASE_COUNT,
) -> tuple[ContinuousPhaseSinusoidalMicrochannel, ...]:
    """Return HMC/LMC channels sampled uniformly in local curvature."""

    if phase_count < 2:
        raise ValueError("phase_count must be at least two")
    definitions = (
        ("HMC", 50.0, 100.0),
        ("LMC", 100.0, 200.0),
    )
    curvature_fractions = np.linspace(0.0, 1.0, phase_count)
    channels: list[ContinuousPhaseSinusoidalMicrochannel] = []
    for source_name, amplitude_um, period_um in definitions:
        angular_frequency = 2.0 * np.pi / period_um
        peak_curvature = amplitude_um * angular_frequency**2

        def curvature_fraction_at_phase(
            phase_fraction: float,
        ) -> float:
            parameter_um = phase_fraction * period_um
            first_derivative = (
                amplitude_um
                * angular_frequency
                * np.cos(angular_frequency * parameter_um)
            )
            second_derivative = (
                -amplitude_um
                * angular_frequency**2
                * np.sin(angular_frequency * parameter_um)
            )
            curvature = (
                abs(second_derivative)
                / (1.0 + first_derivative**2) ** 1.5
            )
            return float(curvature / peak_curvature)

        for phase_index, target_fraction in enumerate(
            curvature_fractions
        ):
            if np.isclose(
                target_fraction,
                0.0,
                atol=1.0e-12,
                rtol=0.0,
            ):
                phase_fraction = 0.0
            elif np.isclose(
                target_fraction,
                1.0,
                atol=1.0e-12,
                rtol=0.0,
            ):
                phase_fraction = 0.25
            else:
                phase_fraction = float(
                    brentq(
                        lambda phase: (
                            curvature_fraction_at_phase(phase)
                            - float(target_fraction)
                        ),
                        0.0,
                        0.25,
                        xtol=1.0e-14,
                        rtol=1.0e-14,
                    )
                )
            channels.append(
                ContinuousPhaseSinusoidalMicrochannel(
                    name=f"{source_name}-P{phase_index:02d}",
                    amplitude_um=amplitude_um,
                    period_um=period_um,
                    source_channel_name=source_name,
                    centre_phase_fraction=phase_fraction,
                    target_curvature_fraction=float(target_fraction),
                    phase_index=phase_index,
                    phase_count=phase_count,
                )
            )
    return tuple(channels)


def build_continuous_phase_geometry(
    channel: ContinuousPhaseSinusoidalMicrochannel,
    parameters: VertexwiseDualShellParameters,
) -> VertexwiseDualShellGeometry:
    """Build a phase geometry with a rigidly tangent-aligned nucleus."""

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
        raise RuntimeError("continuous-phase centre frame is not orthonormal")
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


def static_perturbation_state_record(
    result: StaticPerturbationState,
    base_parameters: VertexwiseDualShellParameters,
) -> dict[str, float | int | str | bool]:
    """Flatten mechanics, morphology, QC, and perturbation metadata."""

    state = result.state
    channel = state.geometry.channel
    if not isinstance(
        channel,
        ContinuousPhaseSinusoidalMicrochannel,
    ):
        raise TypeError(
            "state channel must be "
            "ContinuousPhaseSinusoidalMicrochannel"
        )
    scenario = result.scenario
    actual_parameters = scenario.apply(base_parameters)
    record: dict[str, float | int | str | bool] = {
        "scenario": scenario.name,
        "prediction_role": scenario.prediction_role,
        "group": channel.name,
        "source_channel": channel.source_channel_name,
        "analysis_region": channel.analysis_region,
        "phase_index": channel.phase_index,
        "phase_count": channel.phase_count,
        "centre_phase_fraction": channel.centre_phase_fraction,
        "target_curvature_fraction": (
            channel.target_curvature_fraction
        ),
        "centre_signed_curvature_per_um": (
            channel.signed_maximum_curvature_per_um
        ),
        "centre_curvature_per_um": (
            channel.maximum_curvature_magnitude_per_um
        ),
        "dimensionless_centre_curvature_kappa_rn": (
            channel.maximum_curvature_magnitude_per_um
            * base_parameters.nuclear_equivalent_radius_um
        ),
        "source_peak_curvature_per_um": (
            channel.source_peak_curvature_magnitude_per_um
        ),
        "nominal_pressure_pa": result.nominal_pressure_pa,
        "effective_pressure_pa": result.effective_pressure_pa,
        "initialization": result.initialization,
        "nuclear_surface_modulus_factor": (
            scenario.nuclear_surface_modulus_factor
        ),
        "nuclear_bending_factor": scenario.nuclear_bending_factor,
        "cortical_prestress_factor": (
            scenario.cortical_prestress_factor
        ),
        "cytoplasmic_transfer_factor": (
            scenario.cytoplasmic_transfer_factor
        ),
        "effective_load_factor": scenario.effective_load_factor,
        "actual_nuclear_surface_modulus_n_per_um": (
            actual_parameters.nuclear_effective_modulus_n_per_um
        ),
        "actual_nuclear_bending_coefficient_n_um": (
            actual_parameters.nuclear_bending_regularization_n_um
        ),
        "actual_initial_cortical_tension_n_per_um": (
            actual_parameters.initial_cortical_tension_n_per_um
        ),
        "actual_cytoplasmic_link_stiffness_n_per_um": (
            actual_parameters.cytoplasmic_link_stiffness_n_per_um
        ),
        "actual_cytoplasmic_compression_stiffness_n_per_um": (
            actual_parameters.cytoplasmic_compression_stiffness_n_per_um
        ),
        "vertex_count_per_shell": state.geometry.vertex_count_per_shell,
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
        "nuclear_bending_shape_index": (
            state.energy.nuclear_bending_n_um
            / actual_parameters.nuclear_bending_regularization_n_um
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
        "nuclear_local_zone_p95_effective_tensile_strain": (
            state.wall_zone_p95_nuclear_resultant_n_per_um
            / actual_parameters.nuclear_effective_modulus_n_per_um
        ),
        "nuclear_local_outer_inner_resultant_ratio": (
            state.nuclear_outer_inner_resultant_ratio
        ),
    }
    record.update(_cell_span_curvature_metrics(state))
    record.update(state_morphology(state).as_record())
    return record


RESPONSE_METRICS = (
    "nuclear_local_zone_area_weighted_mean_resultant_n_per_um",
    "nuclear_local_zone_p95_resultant_n_per_um",
    "nuclear_local_zone_peak_resultant_n_per_um",
    "nuclear_local_zone_p95_effective_tensile_strain",
    "nuclear_bending_penalty_n_um",
    "nuclear_bending_shape_index",
    "nuclear_sphericity",
    "nuclear_elongation_ratio",
    "nuclear_negative_gaussian_area_fraction",
    "maximum_link_force_n",
)


def _selected_loaded_records(
    records: Sequence[Mapping[str, object]],
    nominal_pressure_pa: float,
) -> list[Mapping[str, object]]:
    selected = [
        record
        for record in records
        if np.isclose(
            float(record["nominal_pressure_pa"]),
            nominal_pressure_pa,
            atol=1.0e-9,
            rtol=0.0,
        )
    ]
    if not selected:
        raise ValueError(
            f"no records at nominal pressure {nominal_pressure_pa:g} Pa"
        )
    return selected


def build_curvature_responses(
    records: Sequence[Mapping[str, object]],
    nominal_pressure_pa: float = DEFAULT_NOMINAL_PRESSURE_PA,
) -> list[dict[str, float | int | str]]:
    """Summarize monotonic association and endpoint change vs curvature."""

    selected = _selected_loaded_records(
        records,
        nominal_pressure_pa,
    )
    groups = sorted(
        {
            (
                str(record["scenario"]),
                str(record["source_channel"]),
            )
            for record in selected
        }
    )
    responses: list[dict[str, float | int | str]] = []
    for scenario_name, source_name in groups:
        group_records = sorted(
            (
                record
                for record in selected
                if str(record["scenario"]) == scenario_name
                and str(record["source_channel"]) == source_name
            ),
            key=lambda record: float(record["centre_curvature_per_um"]),
        )
        curvature = np.asarray(
            [
                float(record["centre_curvature_per_um"])
                for record in group_records
            ],
            dtype=float,
        )
        if curvature.size < 2 or np.unique(curvature).size < 2:
            raise ValueError(
                "each curvature response requires at least two "
                "distinct curvature values"
            )
        for metric in RESPONSE_METRICS:
            values = np.asarray(
                [float(record[metric]) for record in group_records],
                dtype=float,
            )
            rank_correlation = float(
                spearmanr(curvature, values).statistic
            )
            linear_slope, intercept = np.polyfit(
                curvature,
                values,
                deg=1,
            )
            endpoint_difference = float(values[-1] - values[0])
            responses.append(
                {
                    "scenario": scenario_name,
                    "source_channel": source_name,
                    "nominal_pressure_pa": nominal_pressure_pa,
                    "phase_count": int(curvature.size),
                    "metric": metric,
                    "spearman_rho": rank_correlation,
                    "linear_slope_per_inverse_um": float(
                        linear_slope
                    ),
                    "linear_intercept": float(intercept),
                    "br_minus_sr": endpoint_difference,
                    "br_over_sr": (
                        float(values[-1] / values[0])
                        if values[0] != 0.0
                        else float("nan")
                    ),
                }
            )
    return responses


def build_br_sr_contrasts(
    records: Sequence[Mapping[str, object]],
    nominal_pressure_pa: float = DEFAULT_NOMINAL_PRESSURE_PA,
) -> list[dict[str, float | str]]:
    """Build endpoint bend-versus-straight contrasts for each scenario."""

    selected = _selected_loaded_records(
        records,
        nominal_pressure_pa,
    )
    groups = sorted(
        {
            (
                str(record["scenario"]),
                str(record["source_channel"]),
            )
            for record in selected
        }
    )
    contrasts: list[dict[str, float | str]] = []
    for scenario_name, source_name in groups:
        group_records = [
            record
            for record in selected
            if str(record["scenario"]) == scenario_name
            and str(record["source_channel"]) == source_name
        ]
        straight = [
            record
            for record in group_records
            if str(record["analysis_region"]) == "SR"
        ]
        bend = [
            record
            for record in group_records
            if str(record["analysis_region"]) == "BR"
        ]
        if len(straight) != 1 or len(bend) != 1:
            raise ValueError(
                f"{scenario_name}/{source_name} requires one SR and one BR"
            )
        contrast: dict[str, float | str] = {
            "scenario": scenario_name,
            "source_channel": source_name,
            "nominal_pressure_pa": nominal_pressure_pa,
            "br_group": str(bend[0]["group"]),
            "sr_group": str(straight[0]["group"]),
        }
        for metric in RESPONSE_METRICS:
            br_value = float(bend[0][metric])
            sr_value = float(straight[0][metric])
            contrast[f"{metric}_br_minus_sr"] = br_value - sr_value
            contrast[f"{metric}_br_over_sr"] = (
                br_value / sr_value
                if sr_value != 0.0
                else float("nan")
            )
        contrasts.append(contrast)
    return contrasts


def build_perturbation_effects(
    records: Sequence[Mapping[str, object]],
    nominal_pressure_pa: float = DEFAULT_NOMINAL_PRESSURE_PA,
) -> list[dict[str, float | int | str]]:
    """Compare every non-control state with its matched control state."""

    selected = _selected_loaded_records(
        records,
        nominal_pressure_pa,
    )
    control_lookup: dict[tuple[str, int], Mapping[str, object]] = {}
    for record in selected:
        if str(record["scenario"]) == "control":
            key = (
                str(record["source_channel"]),
                int(record["phase_index"]),
            )
            if key in control_lookup:
                raise ValueError(f"duplicate control record: {key}")
            control_lookup[key] = record
    effects: list[dict[str, float | int | str]] = []
    for record in selected:
        scenario_name = str(record["scenario"])
        if scenario_name == "control":
            continue
        key = (
            str(record["source_channel"]),
            int(record["phase_index"]),
        )
        if key not in control_lookup:
            raise ValueError(f"missing matched control record: {key}")
        control = control_lookup[key]
        effect: dict[str, float | int | str] = {
            "scenario": scenario_name,
            "source_channel": key[0],
            "phase_index": key[1],
            "analysis_region": str(record["analysis_region"]),
            "centre_curvature_per_um": float(
                record["centre_curvature_per_um"]
            ),
            "nominal_pressure_pa": nominal_pressure_pa,
            "effective_pressure_pa": float(
                record["effective_pressure_pa"]
            ),
        }
        for metric in RESPONSE_METRICS:
            perturbed_value = float(record[metric])
            control_value = float(control[metric])
            effect[f"{metric}_difference_from_control"] = (
                perturbed_value - control_value
            )
            effect[f"{metric}_ratio_to_control"] = (
                perturbed_value / control_value
                if control_value != 0.0
                else float("nan")
            )
        effects.append(effect)
    return effects


def build_contrast_retention(
    contrasts: Sequence[Mapping[str, object]],
) -> list[dict[str, float | str]]:
    """Quantify how much of each control BR-SR contrast is retained."""

    control_lookup = {
        str(record["source_channel"]): record
        for record in contrasts
        if str(record["scenario"]) == "control"
    }
    retention_records: list[dict[str, float | str]] = []
    for record in contrasts:
        scenario_name = str(record["scenario"])
        if scenario_name == "control":
            continue
        source_name = str(record["source_channel"])
        if source_name not in control_lookup:
            raise ValueError(
                f"missing control contrast for {source_name}"
            )
        control = control_lookup[source_name]
        retention: dict[str, float | str] = {
            "scenario": scenario_name,
            "source_channel": source_name,
            "nominal_pressure_pa": float(
                record["nominal_pressure_pa"]
            ),
        }
        for metric in RESPONSE_METRICS:
            column = f"{metric}_br_minus_sr"
            perturbed_difference = float(record[column])
            control_difference = float(control[column])
            retained_fraction = (
                perturbed_difference / control_difference
                if control_difference != 0.0
                else float("nan")
            )
            retention[f"{metric}_contrast_retained_fraction"] = (
                retained_fraction
            )
            retention[f"{metric}_contrast_attenuated_fraction"] = (
                1.0 - retained_fraction
            )
        retention_records.append(retention)
    return retention_records


def solve_continuous_curvature_study(
    base_parameters: VertexwiseDualShellParameters,
    scenarios: Sequence[StaticPerturbationScenario] | None = None,
    phase_count: int = DEFAULT_PHASE_COUNT,
    nominal_pressures_pa: Iterable[float] = (
        DEFAULT_NOMINAL_PRESSURE_PA,
    ),
) -> list[StaticPerturbationState]:
    """Solve every phase and acute perturbation from a matched control."""

    scenario_values = tuple(
        default_static_perturbation_scenarios()
        if scenarios is None
        else scenarios
    )
    if not scenario_values:
        raise ValueError("scenarios must not be empty")
    if len({scenario.name for scenario in scenario_values}) != len(
        scenario_values
    ):
        raise ValueError("scenario names must be unique")
    controls = [
        scenario for scenario in scenario_values if scenario.is_control
    ]
    if len(controls) != 1 or controls[0].name != "control":
        raise ValueError(
            "exactly one unchanged scenario named 'control' is required"
        )
    nominal_pressures = np.asarray(
        tuple(nominal_pressures_pa),
        dtype=float,
    )
    if nominal_pressures.ndim != 1 or nominal_pressures.size == 0:
        raise ValueError(
            "nominal_pressures_pa must be a non-empty sequence"
        )
    if np.any(nominal_pressures < 0.0):
        raise ValueError("nominal pressures must be non-negative")

    results: list[StaticPerturbationState] = []
    control_scenario = controls[0]
    perturbed_scenarios = tuple(
        scenario
        for scenario in scenario_values
        if not scenario.is_control
    )
    for channel in default_continuous_phase_channels(phase_count):
        control_parameters = control_scenario.apply(base_parameters)
        geometry = build_continuous_phase_geometry(
            channel,
            control_parameters,
        )
        control_model = VertexwiseDualShellModel(
            geometry,
            control_parameters,
        )
        control_packed: dict[float, np.ndarray] = {}
        for nominal_pressure in nominal_pressures:
            control_state = control_model.solve(
                pressure_drop_pa=float(nominal_pressure),
            )
            results.append(
                StaticPerturbationState(
                    scenario=control_scenario,
                    nominal_pressure_pa=float(nominal_pressure),
                    state=control_state,
                    initialization="independent_reference_geometry",
                )
            )
            control_packed[float(nominal_pressure)] = (
                control_model.pack(
                    control_state.outer_positions_um,
                    control_state.nuclear_positions_um,
                )
            )

        for scenario in perturbed_scenarios:
            scenario_parameters = scenario.apply(base_parameters)
            scenario_geometry = build_continuous_phase_geometry(
                channel,
                scenario_parameters,
            )
            scenario_model = VertexwiseDualShellModel(
                scenario_geometry,
                scenario_parameters,
            )
            for nominal_pressure in nominal_pressures:
                effective_pressure = (
                    float(nominal_pressure)
                    * scenario.effective_load_factor
                )
                state = scenario_model.solve(
                    pressure_drop_pa=effective_pressure,
                    initial_state=control_packed[
                        float(nominal_pressure)
                    ],
                )
                results.append(
                    StaticPerturbationState(
                        scenario=scenario,
                        nominal_pressure_pa=float(nominal_pressure),
                        state=state,
                        initialization="matched_control_loaded_state",
                    )
                )
    return results


def _write_csv_records(
    path: Path,
    records: Sequence[Mapping[str, object]],
) -> None:
    if not records:
        raise ValueError(f"cannot write an empty CSV: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(records[0]),
        )
        writer.writeheader()
        writer.writerows(records)


def save_v8_7_results(
    results: Sequence[StaticPerturbationState],
    base_parameters: VertexwiseDualShellParameters,
    output_directory: Path,
    response_pressure_pa: float = DEFAULT_NOMINAL_PRESSURE_PA,
) -> dict[str, Path]:
    """Save summaries, response analyses, parameters, and full shell states."""

    output_directory.mkdir(parents=True, exist_ok=True)
    if not results:
        raise ValueError("results must not be empty")
    records = [
        static_perturbation_state_record(
            result,
            base_parameters,
        )
        for result in results
    ]
    responses = build_curvature_responses(
        records,
        nominal_pressure_pa=response_pressure_pa,
    )
    contrasts = build_br_sr_contrasts(
        records,
        nominal_pressure_pa=response_pressure_pa,
    )
    effects = build_perturbation_effects(
        records,
        nominal_pressure_pa=response_pressure_pa,
    )
    retention = build_contrast_retention(contrasts)

    paths = {
        "summary": (
            output_directory
            / "v8_7_continuous_curvature_static_summary.csv"
        ),
        "responses": (
            output_directory
            / "v8_7_continuous_curvature_responses.csv"
        ),
        "contrasts": (
            output_directory
            / "v8_7_br_sr_contrasts.csv"
        ),
        "effects": (
            output_directory
            / "v8_7_static_perturbation_effects.csv"
        ),
        "retention": (
            output_directory
            / "v8_7_static_contrast_retention.csv"
        ),
        "scenarios": (
            output_directory
            / "v8_7_static_perturbation_scenarios.csv"
        ),
        "parameters": (
            output_directory
            / "v8_7_base_parameters.csv"
        ),
        "states": (
            output_directory
            / "v8_7_continuous_curvature_static_states.npz"
        ),
    }
    _write_csv_records(paths["summary"], records)
    _write_csv_records(paths["responses"], responses)
    _write_csv_records(paths["contrasts"], contrasts)
    _write_csv_records(paths["effects"], effects)
    _write_csv_records(paths["retention"], retention)

    scenario_lookup = {
        result.scenario.name: result.scenario for result in results
    }
    scenario_records = [
        {
            "scenario": scenario.name,
            "interpretation": scenario.interpretation,
            "prediction_role": scenario.prediction_role,
            "nuclear_surface_modulus_factor": (
                scenario.nuclear_surface_modulus_factor
            ),
            "nuclear_bending_factor": (
                scenario.nuclear_bending_factor
            ),
            "cortical_prestress_factor": (
                scenario.cortical_prestress_factor
            ),
            "cytoplasmic_transfer_factor": (
                scenario.cytoplasmic_transfer_factor
            ),
            "effective_load_factor": (
                scenario.effective_load_factor
            ),
            "dose_calibration_status": (
                "mechanical scenario; not calibrated to molecular dose"
            ),
        }
        for scenario in scenario_lookup.values()
    ]
    _write_csv_records(paths["scenarios"], scenario_records)

    with paths["parameters"].open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("parameter", "value"))
        for field in fields(base_parameters):
            writer.writerow(
                (field.name, getattr(base_parameters, field.name))
            )
        writer.writerow(
            (
                "continuous_scan_branch",
                "uniform local-curvature targets from SR to BR; "
                "phase obtained by inverse sinusoidal-curvature map",
            )
        )
        writer.writerow(
            (
                "biochemical_mapping",
                "none; cPLA2 and Ca2+ are validation observables",
            )
        )
        writer.writerow(
            (
                "perturbation_boundary",
                "directional static mechanical predictions only; "
                "not calibrated drug doses",
            )
        )

    arrays: dict[str, np.ndarray] = {}
    for index, result in enumerate(results):
        state = result.state
        channel = state.geometry.channel
        prefix = (
            f"{index:03d}_{result.scenario.name}_"
            f"{channel.name}_{result.nominal_pressure_pa:.0f}Pa"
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
    np.savez_compressed(paths["states"], **arrays)
    return paths


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--phase-count",
        type=int,
        default=DEFAULT_PHASE_COUNT,
    )
    parser.add_argument(
        "--nominal-pressures-pa",
        type=float,
        nargs="+",
        default=(DEFAULT_NOMINAL_PRESSURE_PA,),
    )
    parser.add_argument(
        "--response-pressure-pa",
        type=float,
        default=DEFAULT_NOMINAL_PRESSURE_PA,
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use the 13 x 12 verification mesh.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenario_names",
        help=(
            "Run only selected named scenarios; repeat the option. "
            "The control is always required."
        ),
    )
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    base_parameters = default_morphology_calibrated_parameters(
        quick=arguments.quick
    )
    available_scenarios = default_static_perturbation_scenarios()
    if arguments.scenario_names:
        requested = set(arguments.scenario_names)
        scenario_lookup = {
            scenario.name: scenario
            for scenario in available_scenarios
        }
        unknown = requested - set(scenario_lookup)
        if unknown:
            raise ValueError(
                "unknown scenario(s): " + ", ".join(sorted(unknown))
            )
        requested.add("control")
        scenarios = tuple(
            scenario
            for scenario in available_scenarios
            if scenario.name in requested
        )
    else:
        scenarios = available_scenarios

    results = solve_continuous_curvature_study(
        base_parameters,
        scenarios=scenarios,
        phase_count=arguments.phase_count,
        nominal_pressures_pa=arguments.nominal_pressures_pa,
    )
    paths = save_v8_7_results(
        results,
        base_parameters,
        arguments.output_directory,
        response_pressure_pa=arguments.response_pressure_pa,
    )
    records = [
        static_perturbation_state_record(
            result,
            base_parameters,
        )
        for result in results
    ]
    for record in records:
        print(
            f"{record['scenario']:40s} "
            f"{record['group']:7s} "
            f"kappa={record['centre_curvature_per_um']:.5f} /um | "
            f"Tnuc(P95/peak)="
            f"{record['nuclear_local_zone_p95_resultant_n_per_um']:.3f}/"
            f"{record['nuclear_local_zone_peak_resultant_n_per_um']:.3f} "
            "nN/um | "
            f"converged={record['optimizer_converged']}"
        )
    print(f"Saved {len(paths)} v8.7 artifacts to {arguments.output_directory}")


if __name__ == "__main__":
    main()
