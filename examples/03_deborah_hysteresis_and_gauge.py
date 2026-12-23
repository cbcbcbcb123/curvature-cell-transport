"""Example 3: Deborah-number hysteresis sweep and 3-term preload gauge-invariance check."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from curvature_cell_transport import load_calibration, load_shell
from curvature_cell_transport.deborah import sweep_deborah_lag
from curvature_cell_transport.preload_invariance import verify_preload_gauge_invariance


def main() -> None:
    params, _ = load_calibration()
    shell = load_shell()

    print("=== 1. Periodic-orbit Deborah hysteresis sweep (HMC, W = 10 um, n = 12) ===")
    taus = (2.0, 10.0, 30.0, 60.0, 80.0, 120.0, 220.0)
    df_deb = sweep_deborah_lag(taus, parameters=params, shell=shell, width_um=10.0, n=12)
    print(f"  {'tau (min)':>10s} {'De_lambda':>10s} {'A_S2 (CCW)':>11s} {'S2 lag/pi':>10s} {'Speed (um/h)':>13s} {'Exit/Crest':>11s}")
    for r in df_deb.itertuples():
        print(
            f"  {r.tau1_min:10.1f} {r.De_lambda:10.4f} {r.area_s2_ccw:11.5f} "
            f"{r.phase_s2_peak_shift:10.4f} {r.speed_um_h:13.3f} {r.exit_crest_continuous_extrema:11.3f}"
        )
    peak = df_deb.loc[df_deb["area_s2_ccw"].idxmax()]
    print(f"  Peak sampled hysteresis: tau={peak['tau1_min']:.1f} min, De_lambda={peak['De_lambda']:.4f}, A_S2={peak['area_s2_ccw']:.5f}")

    print("\n=== 2. Three-term preload gauge invariance: (N_SR, N_FE, N_c) -> +delta_N ===")
    df_inv = verify_preload_gauge_invariance(
        parameters=params, shell=shell, widths=(10.0, 5.911), B_values=(1.0, 0.5),
        delta_Ns=(-0.10, +0.10, +0.25), n=8,
        dt_by_width={10.0: 0.08, 5.911: 0.04},
    )
    print(f"  Combinations verified: {len(df_inv)}")
    print(f"  Max |delta speed|      : {df_inv['speed_err_um_h'].max():.3e} um/h")
    print(f"  Max |delta S2|         : {df_inv['max_s2_err'].max():.3e}")
    print(f"  Max |delta state|      : {df_inv['max_state_err'].max():.3e}")
    print(f"  Max |delta (N_out-N_c)|: {df_inv['excess_n_err_nN_um'].max():.3e} nN/um")


if __name__ == "__main__":
    main()
