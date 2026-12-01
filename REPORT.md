# Report: calibration with arbitrary RFI — tab-sim additions and SBI

*30 November 2026. Scaled-back version of the draft protocol: four effects (E1, E4, E6, E8), one
observational case (calibration), on tab-sim 0.1.0. Code: `src/tabsim_sbi`, `pipeline/`; details
in `docs/`.*

## 1. What was built

tab-sim 0.1.0 is used as a dependency and never modified.

1. **Four additions to tab-sim's model**, as random layers drawn afresh in every simulation:

   | ID | Effect | Implementation |
   |---|---|---|
   | E1 | Arbitrary RFI | power and TLE errors of the listed satellites; catalogue satellites left out of the model; unknown satellites on random circular orbits (prior on offset, altitude, heading and isotropic flux); ground transmitters |
   | E4 | Faint sky | Poisson power-law sources near the pointing |
   | E6 | Receiver compression | per-antenna saturation from total power, on signal and noise |
   | E8 | Heavy tails | Student-t noise, unknown degrees of freedom |

2. **A fast simulator of one scan.** tab-sim runs once for the geometry; every simulation after
   that is a jit-compiled, vmapped JAX function on a GPU. With all effects off it *is* tab-sim:
   it reproduces the stored visibilities of the pipeline's tab-sim 0.1.0 run to 1.2e-8.
3. **Protocol A.** The conventional calibration (MAP fit of a TABASCAL-style model: gains, RFI
   amplitudes of the listed satellites, calibrator; Laplace error bars) is kept, and turned into a
   summary: the model's score at the fit, hardened against the RFI nuisances per antenna. One small
   network per antenna learns the gain posterior from simulations, in two rounds.
4. **A pipeline** (`pipeline/`): tab-sim 0.1.0 runs, the MAP-vs-SBI tests per effect, a showcase
   scan with arbitrary RFI simulated by tab-sim itself, and the figures.

## 2. Does it work?

### Calibration under each effect (4 scans each, 62 gain parameters per scan)

| Effect on | MAP + Laplace: truths inside 1σ | rms z | SBI: truths inside 1σ | rms z | SBI width / Laplace |
|---|---|---|---|---|---|
| none | 0.78 | 0.87 | 0.80 | 0.81 | 1.2× |
| E1 arbitrary RFI | 0.39 | 17.6 | 0.85 | 1.38 | 5.4× |
| E4 faint sky | 0.35 | 2.33 | 0.83 | 0.75 | 4.1× |
| E6 compression | 0.53 | 1.63 | 0.74 | 0.87 | 1.3× |
| E8 heavy tails | 0.50 | 1.40 | 0.71 | 0.96 | 1.6× |
| **all four** | **0.13** | **8.87** | **0.67** | **1.44** | 5.9× |

(Calibrated: 0.68 inside 1σ, rms z = 1.)

* **The conventional error bars are overconfident under every effect.** With all four on, only
  13% of the true gains lie inside the 1σ error bars.
* **SBI's error bars hold the right fraction of truths under every effect**, and when nothing is
  wrong it reproduces the Laplace answer (same gains, 1.2× the width).
* **The χ² gate misses receiver compression**: every E6 fit passes it, yet its error bars are too
  small (rms z 1.6).
* **The cost** is wider error bars (the honest uncertainty), not accuracy: SBI's gains are as good
  as the MAP fit's (better under E6, up to 2× noisier under E1 and E4).
* **Limits.** On the two scans with the strongest unmodelled RFI (χ² 772 and 95) SBI is still
  overconfident (rms z 2.7 and 2.4, against Laplace's 35 and 15). On held-out simulations the
  networks' 68% regions cover 58% (V1), so they are somewhat overconfident away from the observed
  data.

### Showcase: MAP fits on arbitrary RFI simulated by tab-sim

The same scan twice, same true gains: clean (TABASCAL's assumptions), and with tab-sim 0.1.0's
own arbitrary RFI. That includes an unknown satellite passing 4° from the calibrator at up to
410 Jy, the two left-out GPS satellites, the faint field, compression and Student-t noise.

| Scan | MAP χ²/ν | MAP: gain error | MAP + Laplace: truths inside 1σ | SBI: gain error | SBI: truths inside 1σ (rms z) |
|---|---|---|---|---|---|
| clean | 0.99 | 0.21% / 0.14° | 0.63 | 0.25% / 0.27° | 0.77 (0.87) |
| arbitrary RFI | 4,432 | **85% / 80°** | **0.00** | 19% / 21° | 0.39 (2.2) |

On clean data MAP and SBI agree. Under arbitrary RFI the MAP model still follows the visibility
amplitudes, but by absorbing the unknown satellite into its gains, which collapse, with error bars
that claim precision. SBI on the same data is 4× more accurate with 27× wider error bars. That is
a large improvement, but still overconfident at this extreme. Figures: `docs/figures/showcase_*.png`,
described in [docs/10](docs/10_results.md).

### Problems found and fixed while testing

* **The proposal-to-prior correction collapsed.** Importance resampling degenerated (effective
  sample size 1) whenever the proposal was narrower than the prior, collapsing antenna posteriors
  to a point. Replaced by the exact closed-form correction for the network's Gaussian mixture,
  which drops mixture components wider than their proposal (4.5% of them).
* **The networks missed correlations.** Within each antenna, the proposal correlates the gain
  parameters strongly (−0.7); networks trained on per-dimension-standardised inputs came out wider
  than the proposal. Each block is now whitened by its proposal before training.
* **A fit can pass the χ² gate and still be wrong** (E6), so simulations centred on it truncated
  the posterior. The first round now always draws from the prior; the second round concentrates.
* **tab-sim 0.1.0 writer bug**: a run with both TLE and circular-orbit satellites fails
  ("conflicting sizes for dimension 'sat_src'"). Worked around with a second run.

### Not done

* No real data: all E1, E6 and E8 priors are placeholders until checked against MeerKAT GNSS-band
  observations (V3).
* No comparison with TABASCAL's own fits or Paper I/II's HMC posteriors; the calibration model is
  a TABASCAL-style stand-in.
* Small scale: 16 antennas × 3 minutes. A full 64-antenna, 15-minute scan needs the RFI
  calculation chunked in time.

## 3. How to run

```bash
pip install -e ".[pipeline,test]"           # tab-sim 0.1.0 + JAX (GPU recommended)
bash pipeline/run_tabsim.sh                 # tab-sim runs (offline orbits; see README)
python pipeline/check_tabsim_run.py         # parity of the simulator with tab-sim
python pipeline/run_calibration_tests.py    # MAP vs SBI per effect (~31 min on a laptop GPU)
python pipeline/run_showcase.py             # the showcase scan
python pipeline/make_figures.py             # docs/figures/
pytest                                      # 38 tests (~3 min on CPU)
```

## 4. Next steps

1. Run V3 on a real MeerKAT GNSS-band scan to set the E1, E6 and E8 priors.
2. Make the networks calibrated over the whole proposal (ensembles, more simulations per round).
3. Iterate the fit for scans with very strong unmodelled RFI, so the compression keeps more information.
4. Plug TABASCAL itself in as the calibration model and compare with its fits on the same scans.
5. Propose the E1 sampler and the writer fix upstream to tab-sim.
