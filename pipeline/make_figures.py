"""Step 5 of the pipeline: the figures in docs/figures/.

    python pipeline/make_figures.py

From results/showcase.npz (run_showcase.py) and results/calibration_tests.json
(run_calibration_tests.py):

* showcase_fit.png        data and MAP model on one baseline, clean scan vs arbitrary RFI,
                          with the normalised residuals
* showcase_gains.png      one antenna's gain amplitude and phase: truth, MAP +/- Laplace,
                          SBI +/- posterior width
* showcase_zscores.png    (estimate - truth) / error bar for all 62 gain parameters
* calibration_summary.png MAP + Laplace vs SBI per effect: 1-sigma coverage, rms z,
                          gain errors
* v1_coverage.png         Protocol A's held-out coverage (V1)
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import FIGURES, RESULTS  # noqa: E402

SBI, MAP, TRUTH, DATA, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#9a9893", "#52514e"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": TRUTH,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 1.6,
})
os.makedirs(FIGURES, exist_ok=True)


def save(fig, name):
    path = os.path.join(FIGURES, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


LABEL = {"clean": "Clean scan (TABASCAL's assumptions)", "arb": "Arbitrary RFI (E1 + E4 + E6 + E8, tab-sim 0.1.0)"}


def fmt_chi2(x):
    x = float(x)
    return f"{x:.2f}" if x < 10 else f"{x:,.0f}"

sc_path = os.path.join(RESULTS, "showcase.npz")
if os.path.exists(sc_path):
    s = np.load(sc_path)
    t = (s["times"] - s["times"][0]) / 60.0
    noise_sd = np.std(s["d_clean"] - s["truth_clean"]) / np.sqrt(2)

    # ---- data vs MAP model on the baseline the unknown RFI hits hardest --------------
    b = int(np.argmax(np.abs(s["vis_rfi_unk"]).mean(axis=0)))
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for j, name in enumerate(("clean", "arb")):
        d, mu, mu_cal = s[f"d_{name}"][:, b], s[f"{name}_mu"][:, b], s[f"{name}_mu_cal"][:, b]
        a = ax[0, j]
        a.plot(t, np.abs(d), ".", color=DATA, ms=3.5, label="data")
        a.plot(t, np.abs(s[f"truth_{name}"][:, b]), color=TRUTH, lw=1.0, ls="--", label="true signal")
        a.plot(t, np.abs(mu), color=MAP, label="MAP model (calibrator + 2 modelled satellites)")
        a.plot(t, np.abs(mu_cal), color=SBI, lw=1.2, label="MAP model: calibrator part")
        a.set_title(f"{LABEL[name]}\n$\\chi^2/\\nu$ = {fmt_chi2(s[f'{name}_chi2'])}", loc="left")
        a.set_ylabel("|V| (Jy)")
        r = ax[1, j]
        resid = (d - mu) / noise_sd
        r.plot(t, resid.real, ".", color=MUTED, ms=3, label="real")
        r.plot(t, resid.imag, ".", color=SBI, ms=3, label="imag")
        r.axhspan(-3, 3, color="#e6e5e0", zorder=0, label="$\\pm 3\\sigma$")
        lim = 1.1 * max(4.0, float(np.abs(np.concatenate([resid.real, resid.imag])).max()))
        r.set_ylim(-lim, lim)  # each column on its own scale
        r.set_ylabel("(data - MAP) / $\\sigma$")
        r.set_xlabel("time (min)")
    h0, l0 = ax[0, 0].get_legend_handles_labels()
    h1, _ = ax[1, 0].get_legend_handles_labels()
    fig.suptitle(f"MAP fits on baseline {int(s['a1'][b])}-{int(s['a2'][b])} ({float(s['bl_len'][b]):.0f} m), "
                 "where the unknown satellite is brightest", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h0 + h1, l0 + ["residual: real", "residual: imag", "$\\pm 3\\sigma$"], loc="lower center", ncol=4,
               fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    save(fig, "showcase_fit.png")

    # ---- gain curves for the antenna with the largest MAP error under arbitrary RFI ----
    err = np.abs(np.log(s["arb_amp_map"]) - s["logamp_true"]).mean(axis=0)
    p = int(np.argmax(err[1:]) + 1)
    amp_true, ph_true = np.exp(s["logamp_true"][:, p]), np.rad2deg(s["phase_true"][:, p])
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 5.2), sharex=True)
    for j, name in enumerate(("clean", "arb")):
        for i, (key, true, unit) in enumerate((("amp", amp_true, "gain amplitude"), ("ph", ph_true, "gain phase (deg)"))):
            a = ax[i, j]
            lap, sbi = s[f"{name}_{key}_lap"][:, :, p], s[f"{name}_{key}_sbi"][:, :, p]
            a.fill_between(t, lap[0], lap[2], color=MAP, alpha=0.25, lw=0)
            a.fill_between(t, sbi[0], sbi[2], color=SBI, alpha=0.22, lw=0)
            a.plot(t, s[f"{name}_{key}_map"][:, p], color=MAP, label="MAP $\\pm$ Laplace 1$\\sigma$")
            a.plot(t, sbi[1], color=SBI, label="SBI median $\\pm$ 1$\\sigma$")
            a.plot(t, true, color=TRUTH, lw=1.2, ls="--", label="truth")
            if key == "ph":  # keep truth and SBI readable; say where an off-scale MAP phase goes
                lo, hi = min(true.min(), sbi[0].min()), max(true.max(), sbi[2].max())
                pad = max(0.3 * (hi - lo), 2.0)
                a.set_ylim(lo - pad, hi + pad)
                m = s[f"{name}_{key}_map"][:, p]
                if m.min() < lo - pad or m.max() > hi + pad:
                    a.text(0.98, 0.06, f"MAP phase leaves the axis: {m[-1]:,.0f} deg at the end",
                           transform=a.transAxes, ha="right", fontsize=7.5, color=MAP)
            a.set_ylabel(unit)
            if i == 0:
                a.set_title(LABEL[name], loc="left")
            else:
                a.set_xlabel("time (min)")
    ax[0, 0].legend(loc="best", fontsize=7.5)
    fig.suptitle(f"Antenna {p}: the antenna the MAP fit gets most wrong under arbitrary RFI", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "showcase_gains.png")

    # ---- z-scores ----------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    x = np.linspace(-6, 6, 300)
    for j, name in enumerate(("clean", "arb")):
        a = ax[j]
        zl, zs = s[f"{name}_z_lap"], s[f"{name}_z_sbi"]
        bins = np.linspace(-6, 6, 25)
        a.hist(np.clip(zl, -5.99, 5.99), bins, density=True, color=MAP, alpha=0.55,
               label=f"MAP + Laplace (rms {np.sqrt(np.mean(zl**2)):.2f})")
        a.hist(np.clip(zs, -5.99, 5.99), bins, density=True, color=SBI, alpha=0.55,
               label=f"SBI (rms {np.sqrt(np.mean(zs**2)):.2f})")
        a.plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), color=TRUTH, lw=1.2, label="N(0, 1): calibrated")
        a.set_title(LABEL[name], loc="left")
        a.set_xlabel("(estimate - truth) / error bar   (|z| > 6 piled at the edges)")
        a.legend(fontsize=7.5, loc="upper left")
    ax[0].set_ylabel("density (62 gain parameters)")
    fig.tight_layout()
    save(fig, "showcase_zscores.png")
else:
    print("no", sc_path, "- run pipeline/run_showcase.py first")

ct_path = os.path.join(RESULTS, "calibration_tests.json")
if os.path.exists(ct_path):
    ct = json.load(open(ct_path))
    S = ct["summary"]
    scen = list(S)
    xs = np.arange(len(scen))
    w = 0.38
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    for a, key, ylabel, ref in ((ax[0], "in1", "fraction of truths inside 1$\\sigma$", 0.68),
                                (ax[1], "rmsz", "rms of (estimate - truth) / error bar", 1.0)):
        a.bar(xs - w / 2 - 0.01, [S[k][f"map_{key}"] for k in scen], w, color=MAP, label="MAP + Laplace")
        a.bar(xs + w / 2 + 0.01, [S[k][f"sbi_{key}"] for k in scen], w, color=SBI, label="SBI (Protocol A)")
        a.axhline(ref, color=TRUTH, lw=1.0, ls="--", label="calibrated (0.68 inside 1$\\sigma$; rms 1)")
        a.set_ylabel(ylabel)
        a.set_xticks(xs, scen)
    ax[1].set_yscale("log")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=8, bbox_to_anchor=(1.0, 1.02))
    a = ax[2]
    a.bar(xs - w / 2 - 0.01, [S[k]["map_amp_pct"] for k in scen], w, color=MAP)
    a.bar(xs + w / 2 + 0.01, [S[k]["sbi_amp_pct"] for k in scen], w, color=SBI)
    a.set_ylabel("rms gain amplitude error (%)")
    a.set_xticks(xs, scen)
    fig.suptitle(f"Calibration under each effect: {ct['n_obs']} scans per effect, {ct['n_sims']} simulations, "
                 f"{ct['rounds']} rounds", x=0.01, y=1.0, ha="left")
    fig.tight_layout()
    save(fig, "calibration_summary.png")

    if ct.get("v1"):
        fig, a = plt.subplots(figsize=(3.6, 3.4))
        grid = np.linspace(0, 1, 41)
        for name, v in ct["v1"].items():
            lv = np.asarray(v["levels"])
            a.plot(grid, [np.mean(lv <= g) for g in grid], color=SBI, label=f"SBI, scenario '{name}'")
        a.plot([0, 1], [0, 1], color=TRUTH, lw=1.0, ls="--", label="calibrated")
        a.set_xlabel("credible level")
        a.set_ylabel("empirical coverage")
        a.set_title("V1: held-out coverage", loc="left")
        a.legend(fontsize=7.5, loc="upper left")
        fig.tight_layout()
        save(fig, "v1_coverage.png")
else:
    print("no", ct_path, "- run pipeline/run_calibration_tests.py first")
