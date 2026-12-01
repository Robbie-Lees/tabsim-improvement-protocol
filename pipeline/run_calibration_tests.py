"""Step 3 of the pipeline: how well do the protocols work? MAP + Laplace versus SBI, per effect.

    python pipeline/run_calibration_tests.py [--scenarios baseline E1 E4 E6 E8 all] [--n-obs 4] [--n-sims 2000] [--cpu]

For every scenario (no effect, each of E1, E4, E6, E8 alone, all four together) it
draws ``n-obs`` independent "observed" calibrator scans on the tab-sim 0.1.0
geometry: true gains from the prior, every effect's latent variables from its
prior. Each scan gets

* the conventional answer: the MAP fit of the TABASCAL-style model and its Laplace
  error bars; and
* the SBI answer: Protocol A's per-antenna posteriors built on that same MAP fit.

Both are scored on the 62 gain parameters of every scan: the fraction of true
values inside the 1-sigma error bars (0.68 if calibrated), the rms of
(estimate - truth) / error bar (1 if calibrated), and the rms gain amplitude and
phase errors. Results go to results/calibration_tests.json and .npz.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from common import (RESULTS, RFI_LENGTH_SCALE, N_INT_MODEL, SCENARIOS, add_device_arg, gain_param, load_geometry,  # noqa: E402
                    use_device)
from tabsim_sbi import Simulator  # noqa: E402
from tabsim_sbi.protocols import protocol_a, run_protocol, validate_blocks  # noqa: E402
from tabsim_sbi.stress_test import gain_errors  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
p.add_argument("--n-obs", type=int, default=4)
p.add_argument("--n-sims", type=int, default=2000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--rounds", type=int, default=2, help="1: one round; 2: add a sequential round from the round-1 posterior")
p.add_argument("--validate", default="all", help="scenario to run held-out V1 on, or 'none'")
p.add_argument("--tag", default="calibration_tests")
add_device_arg(p)
args = p.parse_args()
use_device(args)

os.makedirs(RESULTS, exist_ok=True)
geom = load_geometry()
gp = gain_param(geom)
print(f"devices: {jax.devices()} | {geom.n_ant} antennas, {geom.n_time} x {geom.int_time:.0f} s, "
      f"{geom.n_int} fine samples, {geom.n_sat} modelled + {geom.n_pool} left-out satellites; theta: {gp.n_params}")

rows, arrays, v1 = [], {}, {}
for scen in args.scenarios:
    sim = Simulator(geom, gp, SCENARIOS[scen])
    spec = protocol_a(sim, n_int_model=N_INT_MODEL, rfi_length_scale=RFI_LENGTH_SCALE)
    simulate = jax.jit(sim.simulate)
    for i in range(args.n_obs):
        key = jax.random.fold_in(jax.random.PRNGKey(2026), 1000 * list(SCENARIOS).index(scen) + i)
        k_true, k_obs, k_run, k_val = jax.random.split(key, 4)
        z_true = jax.random.normal(k_true, (gp.n_params,))
        d = simulate(k_obs, z_true)[0][..., 0]
        t0 = time.time()
        res = run_protocol(k_run, spec, d, n_sims=args.n_sims, batch_size=args.batch, rounds=args.rounds)
        dt = time.time() - t0

        zt = np.asarray(z_true)
        lap_sd = np.sqrt(np.diag(np.asarray(res.laplace_cov)))
        sbi_sd = np.sqrt(np.diag(np.asarray(res.joint_cov)))
        z_lap = (np.asarray(res.map_theta) - zt) / lap_sd
        z_sbi = (np.asarray(res.joint_mean) - zt) / sbi_sd
        map_amp, map_ph = gain_errors(gp, z_true, res.map_theta)
        sbi_amp, sbi_ph = gain_errors(gp, z_true, res.joint_mean)
        row = dict(scenario=scen, obs=i, chi2=float(res.fit.chi2_per_dof), gate=bool(res.fit.passed),
                   map_in1=float(np.mean(np.abs(z_lap) < 1)), map_rmsz=float(np.sqrt(np.mean(z_lap**2))),
                   sbi_in1=float(np.mean(np.abs(z_sbi) < 1)), sbi_rmsz=float(np.sqrt(np.mean(z_sbi**2))),
                   map_amp_pct=100 * map_amp, map_phase_deg=map_ph, sbi_amp_pct=100 * sbi_amp, sbi_phase_deg=sbi_ph,
                   width_ratio=float(np.median(sbi_sd / lap_sd)), n_clipped=int(sum(b.n_clipped for b in res.blocks)),
                   seconds=dt)
        rows.append(row)
        arrays[f"{scen}_{i}_z_lap"], arrays[f"{scen}_{i}_z_sbi"] = z_lap, z_sbi
        print(f"{scen:8s} obs {i}: chi2 {row['chi2']:6.2f} ({'pass' if row['gate'] else 'FAIL'}) | "
              f"MAP+Laplace: in 1sig {row['map_in1']:.2f}, rms z {row['map_rmsz']:5.2f}, err {row['map_amp_pct']:4.1f}% "
              f"{row['map_phase_deg']:4.1f} deg | SBI: in 1sig {row['sbi_in1']:.2f}, rms z {row['sbi_rmsz']:5.2f}, "
              f"err {row['sbi_amp_pct']:4.1f}% {row['sbi_phase_deg']:4.1f} deg | width x{row['width_ratio']:.2f} "
              f"| clipped {row['n_clipped']} | {dt:.0f} s", flush=True)

        if scen == args.validate and i == 0:
            out = validate_blocks(k_val, res, n_test=200, batch_size=args.batch)
            levels = np.concatenate([o["levels"] for o in out])
            v1[scen] = {"levels": levels.tolist(),
                        "min_rank_p": float(min(np.min(o["rank_pvalues"]) for o in out)),
                        "n_dims": int(sum(len(o["rank_pvalues"]) for o in out))}
            grid = np.linspace(0, 1, 21)
            cov = np.array([np.mean(levels <= g) for g in grid])
            print(f"V1 ({scen}, 200 held-out simulations x {len(out)} antennas): max |coverage - nominal| "
                  f"{np.max(np.abs(cov - grid)):.3f}, mean {np.mean(cov - grid):+.3f}", flush=True)

summary = {}
for scen in args.scenarios:
    r = [x for x in rows if x["scenario"] == scen]
    zl = np.concatenate([arrays[f"{scen}_{i}_z_lap"] for i in range(args.n_obs)])
    zs = np.concatenate([arrays[f"{scen}_{i}_z_sbi"] for i in range(args.n_obs)])
    summary[scen] = dict(
        gate_rate=float(np.mean([x["gate"] for x in r])),
        map_in1=float(np.mean(np.abs(zl) < 1)), map_in2=float(np.mean(np.abs(zl) < 2)), map_rmsz=float(np.sqrt(np.mean(zl**2))),
        sbi_in1=float(np.mean(np.abs(zs) < 1)), sbi_in2=float(np.mean(np.abs(zs) < 2)), sbi_rmsz=float(np.sqrt(np.mean(zs**2))),
        map_amp_pct=float(np.median([x["map_amp_pct"] for x in r])), map_phase_deg=float(np.median([x["map_phase_deg"] for x in r])),
        sbi_amp_pct=float(np.median([x["sbi_amp_pct"] for x in r])), sbi_phase_deg=float(np.median([x["sbi_phase_deg"] for x in r])),
        width_ratio=float(np.median([x["width_ratio"] for x in r])), n_values=int(zl.size))

with open(os.path.join(RESULTS, f"{args.tag}.json"), "w") as f:
    json.dump({"rows": rows, "summary": summary, "v1": v1, "n_sims": args.n_sims, "n_obs": args.n_obs,
               "rounds": args.rounds}, f, indent=1)
np.savez(os.path.join(RESULTS, f"{args.tag}.npz"), **arrays)

print("\nscenario  gate  | MAP+Laplace: in1s  in2s  rms z  amp%  ph deg | SBI: in1s  in2s  rms z  amp%  ph deg | width")
for scen, s in summary.items():
    print(f"{scen:8s} {s['gate_rate']:5.2f} | {s['map_in1']:12.2f} {s['map_in2']:5.2f} {s['map_rmsz']:6.2f} {s['map_amp_pct']:5.1f} "
          f"{s['map_phase_deg']:6.1f} | {s['sbi_in1']:9.2f} {s['sbi_in2']:5.2f} {s['sbi_rmsz']:6.2f} {s['sbi_amp_pct']:5.1f} "
          f"{s['sbi_phase_deg']:6.1f} | x{s['width_ratio']:.2f}")
print("(calibrated error bars: in1s 0.68, in2s 0.95, rms z 1.0)")
