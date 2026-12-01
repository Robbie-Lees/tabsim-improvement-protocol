# Protocol A: calibrator scans (variant A1)

## Specification

`protocol_a(simulator, **model_kwargs)`:

* **calibration model** (the conventional fit, TABASCAL / Paper II style): the known calibrator;
  gains from the shared `GainParameterisation`; a complex SE-GP RFI amplitude `A_ps` per antenna
  and **listed** satellite, on the satellites' TLE trajectories (A1: no orbit parameters);
* **θ**: every gain log-amplitude and phase inducing point, **one block per antenna**;
* **η**: every RFI inducing point, hardened against;
* **simulator latents**: everything `SimConfig` switches on (E1, E4, E6, E8). The simulator's RFI
  is generated physically, from sources and orbits, not from η.

`run_protocol(key, spec, d_obs, n_sims, rounds=2)` then runs the steps of
[07](07_fiducial_proposal_npe.md): MAP fit, frozen compression and hardening, simulations from the
prior (or from the Laplace approximation if the fit passes the χ² gate), per-antenna NPE with
prior correction, assembly, and a second round from the first-round posterior.
`result.map_theta` / `result.laplace_cov` are the conventional answer, `result.joint_mean` /
`result.joint_cov` the SBI answer. `validate_blocks` runs V1 on held-out simulations.

## The pipeline's scan

`pipeline/make_tabsim_config.py` configures tab-sim 0.1.0 for a 3-minute calibrator scan:

| | |
|---|---|
| Array | MeerKAT, first 16 antennas (120 baselines, 29–450 m) |
| Time | 2020-10-12 22:13 UTC, 90 × 2 s, 129 fine samples per integration |
| Frequency | one 209 kHz channel at 1.227 GHz (GPS L2) |
| Sky | a 10 Jy calibrator at the phase centre (RA 27°, Dec −30°) and 15 random faint sources, 0.05–1 Jy, within 1° |
| RFI | the 4 GPS satellites within 30° of the pointing, 10⁻⁵ W/Hz each, from offline orbits |
| Gains | unity in tab-sim; the pipeline applies gains drawn from the prior, so the truth is exact |

The calibration model knows the calibrator and the **two brightest satellites** (17–24° away,
peak apparent |A|² 13 and 3 Jy); the other two (21–30° away, ~2 Jy each) are left out. With all
effects off, the simulator reproduces tab-sim's visibilities of this run to 1.2e-8 (`vis_rfi`) and
2.7e-15 (`vis_ast`).

Gain prior: log-amplitude σ = 0.1 and phase σ = 0.3 rad on 2 inducing points per antenna (length
scale 120 s), the reference antenna's phase fixed: 62 parameters. The model's RFI amplitudes use
Paper II's 24 s length scale and 3 fine samples per integration (fringe rates here are ≤ 0.32 Hz).
Every protocol run uses 2,000 simulations over two rounds.

## Results

See [10](10_results.md): MAP + Laplace vs SBI for each effect on scans drawn from the simulator,
held-out coverage (V1), and the showcase MAP fits on tab-sim-simulated arbitrary RFI.

## Variant A2 (not implemented)

Orbit parameters in θ, or unknown satellites in the calibration model. `geometry.circular_orbit`
is differentiable, so an unknown satellite's elements could enter the model as parameters. Expect
strongly non-linear summaries and fringe-wrap aliasing: Fisher-scoring iteration of the fiducial,
and summaries at several expansion points.
