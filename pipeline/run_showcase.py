"""Step 4 of the pipeline: MAP fits and SBI on one scan, clean and with arbitrary RFI.

    python pipeline/run_showcase.py [--n-sims 2000] [--cpu]

Two versions of the same 3-minute, 16-antenna calibrator scan, with the same true gains:

* clean: what TABASCAL assumes -- the calibrator, the two modelled GPS satellites and
  Gaussian thermal noise (the simulator in its tab-sim limit, equal to tab-sim to 1e-8);
* arbitrary RFI: tab-sim 0.1.0's full scene -- the calibrator, 15 faint field sources
  (E4), all four GPS satellites, two of them left out of the model (E1), plus an
  unknown satellite on a circular orbit and a ground transmitter (E1, a second tab-sim
  run) -- with the true gains applied, Student-t noise (E8, nu = 5, scaling tab-sim's
  own noise) and receiver compression from each antenna's total power (E6).

Each scan gets the MAP fit of the TABASCAL-style model (with Laplace error bars) and
Protocol A's SBI posterior (two rounds), with the simulator's priors matching the
scene: baseline for the clean scan, all four effects for the other. Everything the
figures need goes to results/showcase.npz.
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from common import (REPO, RESULTS, N_INT_MODEL, RFI_LENGTH_SCALE, SCENARIOS, add_device_arg, gain_param,  # noqa: E402
                    load_geometry, use_device, zarr_path)
from tabsim_sbi import Simulator, SimConfig, forward as fw  # noqa: E402
from tabsim_sbi.enhancements import heavy_tail as e8, receiver as e6  # noqa: E402
from tabsim_sbi.protocols import protocol_a, run_protocol  # noqa: E402
from tabsim_sbi.stress_test import gain_errors  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n-sims", type=int, default=2000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--nu", type=float, default=5.0)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--data-only", action="store_true", help="build and describe the two scans, then stop")
add_device_arg(p)
args = p.parse_args()
use_device(args)

main = xr.open_zarr(zarr_path())
unk = xr.open_zarr(glob.glob(os.path.join(REPO, "runs", "sbi_showcase", "*", "*.zarr"))[0])
geom = load_geometry()
gp = gain_param(geom)
a1, a2 = np.asarray(geom.a1), np.asarray(geom.a2)
key = jax.random.PRNGKey(args.seed)
k_z, k_clean, k_t, k_sat, k_run1, k_run2, k_lap = jax.random.split(key, 7)

z_true = jax.random.normal(k_z, (gp.n_params,))
g = np.asarray(gp.gains(z_true, 1)[..., 0])  # (t, p)
gg = g[:, a1] * np.conj(g[:, a2])

# --- clean scan: the model family, with Gaussian noise -------------------------------
d_clean, aux_clean = jax.jit(Simulator(geom, gp, SimConfig()).simulate)(k_clean, z_true)
d_clean = np.asarray(d_clean[..., 0])
truth_clean = np.asarray(aux_clean["gains"][..., 0][:, a1] * (aux_clean["vis_ast"] + aux_clean["vis_rfi"])[..., 0]
                         * np.conj(aux_clean["gains"][..., 0][:, a2]))

# --- arbitrary-RFI scan from tab-sim -----------------------------------------------
vis_ast = main.vis_ast.values[..., 0]          # calibrator + 15 faint sources (E4)
vis_rfi_cat = main.vis_rfi.values[..., 0]      # 4 GPS satellites, 2 left out of the model (E1)
vis_rfi_unk = unk.vis_rfi.values[..., 0]       # unknown satellite + ground transmitter (E1)
noise = main.noise_data.values[..., 0] * np.asarray(e8.student_t_scale(k_t, vis_ast.shape, args.nu))  # E8
signal = gg * (vis_ast + vis_rfi_cat + vis_rfi_unk)

# E6: compression from each antenna's total power (SEFD + sky + all RFI), integration means.
n_int = int(main.attrs["n_int_samples"])
def power(A):  # |A|^2 summed over sources, averaged over each integration -> (t, p)
    A2 = (np.abs(np.asarray(A)[..., 0]) ** 2).sum(axis=0)  # (tf, p)
    return A2.reshape(-1, n_int, A2.shape[-1]).mean(axis=1)
S_rfi = power(main.rfi_tle_sat_A.values) + power(unk.rfi_sat_A.values) + power(unk.rfi_stat_A.values)
lmn = main.ast_p_lmn.values
S_ast = float(np.sum(np.asarray(fw.apparent_flux(jnp.asarray(main.ast_p_I.values.mean(1)), jnp.asarray(lmn),
                                                  geom.freqs, geom.dish_d))))
SEFD = float(geom.SEFD[0])
P_tot = SEFD + np.abs(g) ** 2 * (S_ast + S_rfi)  # (t, p)
lo, hi = SCENARIOS["all"].P_sat_log10
P_sat = np.asarray(10 ** jax.random.uniform(k_sat, (geom.n_ant,), minval=lo, maxval=hi))
c = np.asarray(e6.compression_factor(jnp.asarray(P_tot), jnp.asarray(P_sat), SEFD))
cc = c[:, a1] * c[:, a2]
d_arb = cc * (signal + noise)
truth_arb = cc * signal
print(f"arbitrary-RFI scan: |V| unknown RFI mean {np.abs(vis_rfi_unk).mean():.1f} Jy (max {np.abs(vis_rfi_unk).max():.0f}), "
      f"catalogue RFI mean {np.abs(vis_rfi_cat).mean():.1f} Jy; compression factor c_p c_q min {cc.min():.3f}; "
      f"P_sat {np.round(P_sat).astype(int).tolist()}")
if args.data_only:
    sd = float(geom.noise_std[0])
    for name, d, tr in (("clean", d_clean, truth_clean), ("arbitrary RFI", d_arb, truth_arb)):
        print(f"{name}: |V| mean {np.abs(d).mean():.2f} Jy; (data - signal) std per component "
              f"{np.std(d - tr) / np.sqrt(2):.3f} Jy (thermal {sd:.3f})")
    sys.exit(0)

out = {"times": np.asarray(geom.times), "a1": a1, "a2": a2, "bl_len": np.asarray(geom.bl_lengths()),
       "d_clean": d_clean, "truth_clean": truth_clean, "d_arb": d_arb, "truth_arb": truth_arb,
       "vis_rfi_cat": vis_rfi_cat, "vis_rfi_unk": vis_rfi_unk, "vis_ast": vis_ast, "gains_true": g, "cc": cc,
       "z_true": np.asarray(z_true)}
la_t, ph_t = gp.log_amp_phase(z_true)
out["logamp_true"], out["phase_true"] = np.asarray(la_t), np.asarray(ph_t)


def curves(thetas):
    """(n, n_theta) -> amplitude (n, t, p) and phase in degrees (n, t, p)."""
    la, ph = jax.vmap(gp.log_amp_phase)(jnp.asarray(thetas))
    return np.exp(np.asarray(la)), np.rad2deg(np.asarray(ph))


for name, d, scen, k_run in (("clean", d_clean, "baseline", k_run1), ("arb", d_arb, "all", k_run2)):
    sim = Simulator(geom, gp, SCENARIOS[scen])
    spec = protocol_a(sim, n_int_model=N_INT_MODEL, rfi_length_scale=RFI_LENGTH_SCALE)
    res = run_protocol(k_run, spec, jnp.asarray(d), n_sims=args.n_sims, batch_size=args.batch, rounds=2)
    zt = np.asarray(z_true)
    lap_sd = np.sqrt(np.diag(np.asarray(res.laplace_cov)))
    sbi_sd = np.sqrt(np.diag(np.asarray(res.joint_cov)))
    z_lap = (np.asarray(res.map_theta) - zt) / lap_sd
    z_sbi = (np.asarray(res.joint_mean) - zt) / sbi_sd
    m_amp, m_ph = gain_errors(gp, z_true, res.map_theta)
    s_amp, s_ph = gain_errors(gp, z_true, res.joint_mean)
    print(f"{name:5s}: MAP chi2 {res.fit.chi2_per_dof:.2f} ({'pass' if res.fit.passed else 'FAIL'}) | MAP+Laplace in 1sig "
          f"{np.mean(np.abs(z_lap) < 1):.2f}, rms z {np.sqrt(np.mean(z_lap**2)):.2f}, err {100*m_amp:.2f}% {m_ph:.2f} deg | "
          f"SBI in 1sig {np.mean(np.abs(z_sbi) < 1):.2f}, rms z {np.sqrt(np.mean(z_sbi**2)):.2f}, err {100*s_amp:.2f}% "
          f"{s_ph:.2f} deg | width x{np.median(sbi_sd / lap_sd):.2f}", flush=True)

    mu_cal, mu_rfi = (np.asarray(x) for x in res.spec.model.mu_parts(res.fit.phi))
    lap_draws = np.asarray(jax.random.multivariate_normal(k_lap, res.map_theta, res.laplace_cov, (400,)))
    n = min(400, min(b.samples.shape[0] for b in res.blocks))
    sbi_draws = np.zeros((n, gp.n_params))
    for b, pos in zip(res.blocks, res.hardener.blocks):
        sbi_draws[:, pos] = np.asarray(b.samples[:n])
    amp_map, ph_map = curves(np.asarray(res.map_theta)[None])
    amp_lap, ph_lap = curves(lap_draws)
    amp_sbi, ph_sbi = curves(sbi_draws)
    out.update({
        f"{name}_mu": mu_cal + mu_rfi, f"{name}_mu_cal": mu_cal, f"{name}_mu_rfi": mu_rfi,
        f"{name}_chi2": res.fit.chi2_per_dof, f"{name}_gate": res.fit.passed,
        f"{name}_z_lap": z_lap, f"{name}_z_sbi": z_sbi,
        f"{name}_err": np.array([100 * m_amp, m_ph, 100 * s_amp, s_ph]),
        f"{name}_amp_map": amp_map[0], f"{name}_ph_map": ph_map[0],
        f"{name}_amp_lap": np.percentile(amp_lap, [16, 50, 84], axis=0), f"{name}_ph_lap": np.percentile(ph_lap, [16, 50, 84], axis=0),
        f"{name}_amp_sbi": np.percentile(amp_sbi, [16, 50, 84], axis=0), f"{name}_ph_sbi": np.percentile(ph_sbi, [16, 50, 84], axis=0),
        f"{name}_width_ratio": float(np.median(sbi_sd / lap_sd)),
    })

os.makedirs(RESULTS, exist_ok=True)
np.savez(os.path.join(RESULTS, "showcase.npz"), **out)
print("saved", os.path.join(RESULTS, "showcase.npz"))
