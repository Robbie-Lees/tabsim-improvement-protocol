# Results: MAP + Laplace vs SBI on the tab-sim 0.1.0 calibrator scan

Everything here is produced by `pipeline/` on the scan described in [09](09_protocol_A.md):
16 MeerKAT antennas, 3 minutes at 1.227 GHz, a 10 Jy calibrator, 62 gain parameters. "MAP +
Laplace" is the conventional TABASCAL-style answer; "SBI" is Protocol A with 2,000 simulations in
two rounds. Each run takes 1–2.5 minutes on a laptop GPU (RTX 5070, 8 GB); the 24 runs of §1
take 31 minutes.

## 1. Calibration under each effect

`pipeline/run_calibration_tests.py`: for every scenario, 4 independent scans with true gains and
every effect's latent variables drawn from their priors (so 248 gain parameters per scenario).
The scans come from the simulator itself: this tests the inference when the simulator is right.

| Effect on | fits passing the χ² gate | MAP + Laplace: inside 1σ / 2σ | rms z | SBI: inside 1σ / 2σ | rms z | SBI / Laplace width | rms gain error, MAP vs SBI |
|---|---|---|---|---|---|---|---|
| none | 4/4 | 0.78 / 0.97 | 0.87 | 0.80 / 0.98 | 0.81 | 1.2× | 0.2% vs 0.2% |
| E1 arbitrary RFI | 1/4 | 0.39 / 0.63 | **17.6** | 0.85 / 0.92 | 1.38 | 5.4× | 0.4% vs 0.8% |
| E4 faint sky | 1/4 | 0.35 / 0.66 | 2.33 | 0.83 / 0.98 | 0.75 | 4.1× | 0.7% vs 1.0% |
| E6 compression | **4/4** | 0.53 / 0.78 | 1.63 | 0.74 / 0.98 | 0.87 | 1.3× | 0.6% vs 0.3% |
| E8 heavy tails | 0/4 | 0.50 / 0.88 | 1.40 | 0.71 / 0.96 | 0.96 | 1.6× | 0.3% vs 0.3% |
| **all four** | 0/4 | **0.13 / 0.26** | **8.87** | **0.67 / 0.89** | **1.44** | 5.9× | 1.5% vs 1.5% |

Calibrated error bars put 0.68 / 0.95 of the truths inside 1σ / 2σ and have rms z = 1, where
`z = (estimate − truth) / error bar`. Gain errors are the median over scans of the rms amplitude
error over antennas and time. Full table per scan: `results/calibration_tests.json`.

![Calibration summary](figures/calibration_summary.png)

What this shows:

1. **Without any effect, SBI ≈ Laplace**: the same gains (0.2%) and the same, calibrated error bars
   (1.2× the width). The machinery does no harm when the model is right.
2. **Every effect makes the conventional error bars overconfident**, the worst being arbitrary RFI
   (rms z 17.6, dominated by one scan with a bright unknown emitter, χ² 772) and all four together
   (only 13% of truths inside 1σ). **SBI's 1σ intervals hold the right fraction of truths**
   (0.67–0.85) for every effect and with all four on. Its rms z is 0.75–1.44; the excess above 1
   comes from the two most extreme scans (point 5).
3. **The χ² gate does not detect E6.** Receiver compression looks like a gain change, so every E6
   fit passes the gate while its Laplace errors are too small (rms z 1.63). This is why the first
   SBI round now always uses the prior ([07](07_fiducial_proposal_npe.md)).
4. **The price is width, not accuracy.** SBI's posteriors are 1.2–5.9× wider than Laplace's,
   which is the honest uncertainty under the effects, not a defect. Its posterior mean is as good a
   point estimate as the MAP fit: equal with no effect, with E8 and with all four on, better under
   E6 (0.3% vs 0.6%), up to 2× noisier under E1 and E4. What SBI adds is error bars that can be
   trusted.
5. **Extreme RFI is still a problem.** On the two scans with the strongest unmodelled RFI
   (χ² 772 and 95), SBI's rms z is 2.7 and 2.4: far better than Laplace's 35 and 15, but
   overconfident. The compression at a badly biased fit loses too much information for 2,000
   simulations to recover.

## 2. Held-out coverage (V1)

`validate_blocks` on the first "all four" scan: 200 fresh simulations from the final proposal,
16 antenna networks, 62 dimensions.

| Credible level | 0.50 | 0.68 | 0.90 | 0.95 |
|---|---|---|---|---|
| Empirical coverage | 0.43 | 0.58 | 0.80 | 0.87 |

![V1 coverage](figures/v1_coverage.png)

The networks are somewhat **overconfident over their proposal** (coverage up to 0.11 below
nominal; mean −0.054). The smallest SBC rank p-value, 0.002 over 62 dimensions, is not significant
after a Bonferroni correction (0.05/62 = 0.0008). The scan-level results above are calibrated
because the observed summaries sit near the centre of the proposal, where the networks are best
trained; V1 averages over the whole (2× inflated) proposal. Ensembles or more simulations per
round are the next step. Of 1,536 mixture components across all runs, 69 (4.5%) were wider than
their proposal and dropped in the prior correction.

## 3. Showcase: MAP fits on tab-sim's arbitrary RFI

`pipeline/run_showcase.py`: two versions of the same scan with the same true gains.

* **Clean**: what TABASCAL assumes. The calibrator, the two modelled satellites, Gaussian noise.
* **Arbitrary RFI**, built from tab-sim 0.1.0's own output rather than this package's simulator:
  - the calibrator and its 15 faint field sources (E4);
  - all four GPS satellites, two of them unknown to the model (E1);
  - from a second tab-sim run, an **unknown satellite** on a circular 10,000 km orbit passing ~4° from
    the calibrator, and a ground transmitter 40 km away (E1; on the horizon, in the far sidelobes,
    it adds only ~0.02 Jy);
  - Student-t noise with ν = 5, scaling tab-sim's own noise (E8);
  - receiver compression from each antenna's total power, `c_p c_q` down to 0.71 (E6).

The unknown satellite dominates the scan: |V| 28 Jy on average and 410 Jy at its peak, against the
10 Jy calibrator and 6.5 Jy from the catalogue satellites. It is inside the simulator's E1 prior
(`S_iso ≈ 2×10⁴ Jy`, offset 4°), but it was simulated by tab-sim, not drawn by the simulator SBI is
trained on, so this scan also tests a simulator that is not exactly right.

| Scan | MAP χ²/ν | MAP + Laplace: inside 1σ | rms z | rms gain error | SBI: inside 1σ | rms z | rms gain error | SBI / Laplace width |
|---|---|---|---|---|---|---|---|---|
| clean | 0.99 | 0.63 | 1.09 | 0.21% / 0.14° | 0.77 | 0.87 | 0.25% / 0.27° | 1.4× |
| arbitrary RFI | 4,432 | **0.00** | **645** | **85% / 80°** | 0.39 | 2.23 | 19% / 21° | 27× |

![MAP fits](figures/showcase_fit.png)

*Data and MAP model on the baseline where the unknown satellite is brightest. Clean scan (left):
the model fits to the noise. Arbitrary RFI (right): the model still follows the visibility
amplitudes, by turning the listed satellites' RFI amplitudes and the gains into whatever reproduces
the data. Its calibrator part (blue) collapses towards zero, and the residuals reach 200σ.*

![Gain curves](figures/showcase_gains.png)

*One antenna's gain, the one the MAP fit gets most wrong. Clean scan: MAP, SBI and truth coincide.
Arbitrary RFI: the MAP gain amplitude falls to zero within 30 s and its phase (meaningless at zero
amplitude) runs off by thousands of degrees, with Laplace error bars too narrow to see. The SBI
posterior stays near the truth with a wide error band, though here the truth sits at its edge.*

![z-scores](figures/showcase_zscores.png)

What the showcase shows:

1. **On clean data the two answers agree**: MAP and SBI give the same gains (0.2–0.3% / 0.1–0.3°)
   and calibrated error bars. SBI costs nothing when the model is right.
2. **Under arbitrary RFI the MAP fit fails silently in the gains.** The model reproduces the
   visibility amplitudes reasonably well by absorbing the unknown satellite into gains and RFI
   amplitudes, so the gains come out wrong by 85% / 80° while the Laplace error bars claim
   precision: no true gain lies inside them. Only the χ² gate (4,432) flags it.
3. **SBI degrades gracefully.** On the same data, with the same compression at the same broken
   fit, its gains are 4× more accurate (19% / 21°) and its error bars are 27× wider. That is closer
   to honest, but not calibrated: 39% of truths inside 1σ, rms z 2.2. A 410 Jy emitter 4° from the
   calibrator is the extreme end of the prior, and as in the two most extreme test scans of §1, the
   compression at a badly biased fit keeps too little information.
