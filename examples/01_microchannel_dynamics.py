"""Example 1: Simulate microchannel migration across Straight, R100, R50, LMC, and HMC geometries."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from curvature_cell_transport import load_calibration, load_shell, observables, simulate, standard_profiles


def main() -> None:
    p_base, cal = load_calibration()
    shell = load_shell()

    print("=== Delayed mechanochemical switch at measured mean width W_ch = 5.911 um ===")
    p_w = replace(p_base, width_um=5.911)
    profs = standard_profiles(shell, p_w)

    scenarios = [
        ("WT (G=1.0, B=1.0)", p_w),
        ("Gain-blocked (G=0.0, B=1.0)", replace(p_w, G=0.0)),
        ("AACOCF3 scenario", replace(p_w, G=cal["G_AAC"], basal_motor=cal["basal_motor_AAC"])),
        ("siLMNA scenario (B=0.5)", replace(p_w, B=cal["B_LMNA_scenario"])),
    ]

    for label, params in scenarios:
        print(f"\n[{label}]")
        print(f"  {'Geometry':10s} {'Speed (um/h)':>13s} {'Mean S2':>9s} {'Mean u_a':>9s} {'P_net/P_0':>10s} {'Mass err':>10s}")
        for prof in profs:
            run = simulate(
                prof, params, n=8, dt=0.04, cycles=4,
                circle_horizon_min=1600.0 if prof.shape == "circle" else None,
            )
            v_um_min, mass_err, trace = observables(prof, params, run)
            p_net_norm = (trace["pushing_nN"].mean() + trace["traction_nN"].mean()) / (params.basal_motor * params.push_nN)
            print(
                f"  {prof.name:10s} {v_um_min * 60.0:13.3f} {trace['signal2'].mean():9.4f} "
                f"{trace['axial'].mean():9.4f} {p_net_norm:10.3f} {mass_err:10.2e}"
            )


if __name__ == "__main__":
    main()
