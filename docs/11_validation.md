# Validation (protocol §6)

| | What | Where | State |
|---|---|---|---|
| V0 | Gaussian limit reproduces tab-sim | simulator parity ([02](02_forward_model.md)); `tests/test_zarr_parity.py` on the pipeline's run | Done: `vis_rfi` to 1.2e-8, `vis_ast` to 2.7e-15 against tab-sim 0.1.0. A comparison with Paper I/II's HMC posteriors needs those chains and is not done |
| V1 | SBC and coverage on held-out simulations | [`validation/calibration.py`](../src/tabsim_sbi/validation/calibration.py), `protocols.validate_blocks` | Run on the pipeline's "all four effects" scenario ([10](10_results.md)) |
| V1′ | Coverage of the truth on independent "observed" scans | `pipeline/run_calibration_tests.py` | Done per effect: MAP + Laplace vs SBI ([10](10_results.md)) |
| V2 | Compression loss: Gaussian vs Student-t score vs learned compressor | `run_protocol(nu=...)` gives the first two | Not run. Natural next step under E8 |
| V3 | Realism vs real MeerKAT GNSS-band data | | Not done here: needs real data. It is what should set the E1, E6 and E8 priors |
| V4 | Posterior predictive checks | simulator with posterior draws | Straightforward once real data are in |

## V1 in practice

The per-antenna NPEs are amortised over their proposal, so fresh proposal draws test them
directly: SBC rank histograms (χ² uniformity p-values per dimension) and expected-coverage curves
(Hermans et al. 2022: the HPD credibility level at which the truth sits). The closed-form prior
correction is exact for a calibrated network, so V1 is run on the networks of the final round,
before the correction. After every
change to the simulator's priors, re-run `validate_blocks`.

## V1′: coverage on independent scans

V1 asks whether the networks are calibrated on average over their proposal. The question a user
asks is narrower: on *this* scan, does the error bar cover the truth? `run_calibration_tests.py`
draws independent scans from the simulator (true gains and every effect's latent variables from
their priors), runs the conventional MAP fit and Protocol A on each, and scores both on the 62 gain
parameters with

* the fraction of truths inside the 1σ (and 2σ) error bars: 0.68 (0.95) if calibrated;
* the rms of `z = (estimate − truth) / error bar`: 1 if calibrated, > 1 if overconfident.

These scans come from the same simulator SBI is trained on, so they test the inference under a
correct simulator. The showcase scan of [10](10_results.md), whose unknown emitters are simulated by
tab-sim itself, is the test where the simulator is not exactly right.
