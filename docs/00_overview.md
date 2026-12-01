# Overview: calibration with arbitrary RFI

This repository adds four non-Gaussian effects to [tab-sim](https://github.com/chrisfinlay/tab-sim)
0.1.0 and uses them for simulation-based inference (SBI) in the simplest observational case:
**calibrating the antenna gains on a calibrator scan whose RFI is not fully known.** tab-sim is
imported and never modified.

| ID | Effect | What the calibration model assumes | What the simulator adds |
|---|---|---|---|
| E1 | arbitrary RFI | the listed satellites on their TLE orbits, nothing else | power and TLE errors of the listed satellites, catalogue satellites left out of the list, unknown satellites on random orbits, ground transmitters |
| E4 | faint sky | the calibrator alone | a Poisson power-law population of faint sources near the pointing |
| E6 | receiver compression | a linear receiver | per-antenna saturation driven by each antenna's total power |
| E8 | heavy tails | Gaussian noise | Student-t noise with unknown degrees of freedom |

These are the first additions to tab-sim we would like to make. The rest of the draft
protocol (realistic RFI signals, signal-dependent noise, gain residuals, ionosphere, target fields)
is out of scope here.

## The design

SBI for one scan needs 10³–10⁴ simulations **of that scan**. Re-running tab-sim's pipeline (dask
graph, SGP4, zarr writing) for each would spend almost all the time on work that does not change.
What is fixed per observation (times, antenna positions, pointing, uvw, the trajectories of the
listed satellites, the known sky) is read once from an ordinary tab-sim run into an
`ObservationGeometry`. A simulation is then a pure JAX function of a PRNG key and the gain
parameters θ. It is jit-compiled, vmapped and run on a GPU:

```
tab-sim 0.1.0 run (once) ─► ObservationGeometry ─► Simulator.simulate(key, θ)    × 10³–10⁴, vmapped
                             (geometry.py)            ├─ E1: listed, left-out, unknown and ground emitters
                                                      ├─ RFI coherency (Airy beam, near-field fringes)
                                                      ├─ sky coherency: calibrator + E4 faint sources
                                                      ├─ gains from θ
                                                      ├─ thermal noise × E8 Student-t factor
                                                      └─ E6 compression from each antenna's total power
```

With every effect off, the simulator reproduces tab-sim: its RFI visibilities agree with the
stored ones of the pipeline's tab-sim 0.1.0 run to 1.2e-8 ([02](02_forward_model.md)).

## The inference: Protocol A

The conventional answer is TABASCAL's (Paper II): a MAP fit of a model with the gains, a
complex RFI amplitude per listed satellite and antenna, and the known calibrator, with Laplace
error bars. Protocol A keeps that fit and turns it into a summary of the data:

1. **Fit** the model (Gauss–Newton with matrix-free CG) and freeze it at the MAP point φ\*.
2. **Compress** the data to the score of the model at φ\*, and **harden** it against the RFI
   nuisances, one block per antenna ([05](05_score_compression.md), [06](06_hardening.md)).
3. **Simulate** thousands of scans with all four effects, compressing each the same way.
4. **Learn** one small posterior network per antenna, correct for the proposal, and assemble the
   joint gain posterior; repeat once from that posterior (two rounds) ([07](07_fiducial_proposal_npe.md)).

The compression model is wrong under every one of E1, E4, E6 and E8. That costs the summaries
optimality, not validity (Alsing & Wandelt 2018): the posterior is correct for the simulator's
priors because the data and every simulation go through the same compression.

## Map of the repository

| Piece | Code | Doc |
|---|---|---|
| Audit of tab-sim 0.1.0 and the noise convention | | [01](01_baseline_audit.md) |
| Geometry cache, Gaussian-limit forward model | `geometry.py`, `forward.py`, `gains.py`, `simulator.py` | [02](02_forward_model.md) |
| E1 arbitrary RFI | `enhancements/emitters.py`, `geometry.circular_orbit` | [04](04_E1_arbitrary_rfi.md) |
| Score compression | `compression/model.py`, `compression/score.py` | [05](05_score_compression.md) |
| Matrix-free hardening | `compression/hardening.py` | [06](06_hardening.md) |
| MAP fit, proposal, per-antenna NPE, second round | `compression/fiducial.py`, `inference/`, `protocols.py` | [07](07_fiducial_proposal_npe.md) |
| E4, E6, E8 | `enhancements/sky.py`, `receiver.py`, `heavy_tail.py` | [08](08_E4_E6_E8.md) |
| Protocol A | `protocols.protocol_a`, `run_protocol` | [09](09_protocol_A.md) |
| The pipeline's results: MAP vs SBI, showcase MAP fits | `pipeline/` | [10](10_results.md) |
| Validation | `validation/`, `protocols.validate_blocks` | [11](11_validation.md) |
| Open points | | [12](12_open_points.md) |

## Running the pipeline

```bash
bash pipeline/run_tabsim.sh                 # 1. tab-sim 0.1.0: the calibrator scan + the unknown emitters (~1 min)
python pipeline/check_tabsim_run.py         # 2. satellites in the scan; simulator vs tab-sim parity
python pipeline/run_calibration_tests.py    # 3. MAP + Laplace vs SBI under each effect (~31 min on a laptop GPU)
python pipeline/run_showcase.py             # 4. MAP fits and SBI on one scan, clean and with arbitrary RFI
python pipeline/make_figures.py             # 5. docs/figures/
```
