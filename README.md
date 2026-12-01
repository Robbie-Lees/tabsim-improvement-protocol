# tabsim-improvement-protocol

Calibration with **arbitrary RFI**: four non-Gaussian additions to
[tab-sim](https://github.com/chrisfinlay/tab-sim) 0.1.0, and simulation-based inference (SBI) that
turns a conventional MAP calibration fit into calibrated gain posteriors when the RFI is not what
the model assumes. tab-sim is used as a dependency and **never modified**. The package is `tabsim_sbi`.

| ID | Effect | The calibration model assumes | The simulator adds |
|---|---|---|---|
| E1 | arbitrary RFI | the listed satellites on their TLE orbits | power and orbit errors of those, catalogue satellites left out, unknown satellites on random orbits, ground transmitters |
| E4 | faint sky | the calibrator alone | a Poisson power-law population of faint sources |
| E6 | receiver compression | a linear receiver | per-antenna saturation from total power |
| E8 | heavy tails | Gaussian noise | Student-t noise |

## Idea in one paragraph

Run tab-sim once to get the scan's geometry (SGP4 trajectories, antenna positions, uvw, known
sky). Simulate that scan thousands of times with a pure JAX forward model that equals tab-sim in
the Gaussian limit and adds E1, E4, E6 and E8 as random layers. Fit the TABASCAL-style calibration
model (gains + RFI amplitudes of the listed satellites + calibrator) to the data once, compress the
data and every simulation to that model's score at the fit, harden it against the RFI nuisances per
antenna, and learn one small posterior network per antenna (two rounds). The fit's own Laplace
error bars are the conventional answer; the SBI posterior is the improvement.

## Results

On a 16-antenna, 3-minute MeerKAT calibrator scan simulated with tab-sim 0.1.0 (62 gain
parameters; details in [docs/10](docs/10_results.md)):

| Effect on (4 scans each) | MAP + Laplace: truths inside 1σ | rms z | SBI: truths inside 1σ | rms z | SBI width / Laplace |
|---|---|---|---|---|---|
| none | 0.78 | 0.87 | 0.80 | 0.81 | 1.2× |
| E1 arbitrary RFI | 0.39 | 17.6 | 0.85 | 1.38 | 5.4× |
| E4 faint sky | 0.35 | 2.33 | 0.83 | 0.75 | 4.1× |
| E6 compression | 0.53 | 1.63 | 0.74 | 0.87 | 1.3× |
| E8 heavy tails | 0.50 | 1.40 | 0.71 | 0.96 | 1.6× |
| **all four** | **0.13** | **8.87** | **0.67** | **1.44** | 5.9× |

Calibrated: 0.68 inside 1σ, rms z = 1. The conventional error bars are overconfident under every
effect; SBI's hold the right fraction of truths, with gains as accurate as the MAP fit's. It is
still overconfident on the most extreme scans (rms z 2.4–2.7 where Laplace gives 15–35), and its
networks are somewhat overconfident on held-out simulations (68% regions cover 58%).

![Calibration summary](docs/figures/calibration_summary.png)

**Showcase** (`pipeline/run_showcase.py`): the same scan, clean and with tab-sim's own arbitrary
RFI, including an unknown satellite passing 4° from the calibrator at up to 410 Jy. On the clean
scan MAP and SBI agree (0.2% / 0.1–0.3° gain errors). With arbitrary RFI the MAP fit absorbs the
satellite into the gains, which come out 85% / 80° wrong with error bars that cover none of them;
SBI on the same data is 4× more accurate with 27× wider (still somewhat overconfident) error bars.

![MAP fits](docs/figures/showcase_fit.png)
![Gain curves](docs/figures/showcase_gains.png)

## Run the pipeline

Every step is a Python script run from the repository folder, so the commands are the same in
PowerShell, cmd, bash, zsh or WSL. Nothing needs installing beyond the requirements: the scripts
find the package in `src/` themselves.

```
pip install -r requirements.txt
python pipeline/run_tabsim.py               # 1. tab-sim: the calibrator scan + the unknown emitters (~2 min)
python pipeline/check_tabsim_run.py         # 2. satellites in the scan; simulator vs tab-sim parity
python pipeline/run_calibration_tests.py    # 3. MAP + Laplace vs SBI under each effect (~31 min on a laptop GPU)
python pipeline/run_showcase.py             # 4. MAP fits and SBI on one scan, clean and with arbitrary RFI (~6 min)
python pipeline/make_figures.py             # 5. docs/figures/
```

* **GPU or CPU.** Steps 2–4 use a GPU when JAX can see one (NVIDIA on Linux or WSL, with JAX's CUDA
  build: see `requirements.txt`), otherwise the CPU; `--cpu` forces the CPU. Step 3 is the long
  one: expect hours rather than minutes on a CPU, or run fewer scans (`--n-obs 1`).
* **Offline orbits.** The tab-sim run contacts no orbit service (`offline: true`, orbits from a local
  file). It needs the GPS orbit table for 2020-10-12 in tab-sim 0.0.9's cache format
  (`2020-10-12-navstar.json`). tab-sim 0.0.9 left these caches in its package folder, where the
  script looks by default; with a fresh 0.1.0 install, pass the file:
  `python pipeline/run_tabsim.py --orbit-cache <path to 2020-10-12-navstar.json>`.
* **Where things go.** tab-sim works in your system's temporary folder (`--stage-dir` to change it;
  on WSL keep it off `/mnt/...`) and the finished runs land in `runs/`; results go to `results/`
  and figures to `docs/figures/`, all inside the repository.

## Tests

```
pytest -m "not slow"                   # unit tests, ~2 min on CPU
pytest                                 # + Protocol A end to end, ~3 min
```

The parity test against tab-sim (`tests/test_zarr_parity.py`) uses the pipeline's run in `runs/`
when there is one, and is skipped otherwise. To check another tab-sim output instead, set the
environment variable `TABSIM_SBI_TEST_ZARR` to its `.zarr` path.

## Minimal use

```python
import jax
from tabsim_sbi import GainParameterisation, SimConfig, Simulator, from_tabsim_zarr
from tabsim_sbi.enhancements.sky import FaintSkyConfig
from tabsim_sbi.protocols import protocol_a, run_protocol

geom = from_tabsim_zarr("obs.zarr", modelled=[0, 1], known_sources=[0])   # other satellites: left out
gains = GainParameterisation(geom.times, geom.n_ant, n_g=2)
sim = Simulator(geom, gains, SimConfig(
    tle_sigma_rtn=(40, 180, 50), unmodelled_prob=0.5, unmodelled_log10_Pv=(-6, -4),   # E1
    n_random_sat=2, random_sat_prob=0.5, n_ground=1, ground_prob=0.5,
    faint_sky=FaintSkyConfig(rate=15, S_min=0.05, S_max=1.0),                         # E4
    P_sat_log10=(2.8, 3.5),                                                            # E6
    student_log10_nu=(0.5, 1.3)))                                                      # E8

result = run_protocol(jax.random.PRNGKey(0), protocol_a(sim), d_obs, n_sims=2000, rounds=2)
result.map_theta, result.laplace_cov   # the conventional answer: MAP fit + Laplace errors
result.joint_mean, result.joint_cov    # the SBI gain posterior (standardised units)
```

## Documentation

| | |
|---|---|
| Overview | [docs/00_overview.md](docs/00_overview.md) |
| Audit of tab-sim 0.1.0; the noise convention | [docs/01_baseline_audit.md](docs/01_baseline_audit.md) |
| Geometry cache and Gaussian-limit forward model | [docs/02_forward_model.md](docs/02_forward_model.md) |
| E1 arbitrary RFI | [docs/04_E1_arbitrary_rfi.md](docs/04_E1_arbitrary_rfi.md) |
| Score compression | [docs/05_score_compression.md](docs/05_score_compression.md) |
| Matrix-free hardening | [docs/06_hardening.md](docs/06_hardening.md) |
| MAP fit, proposal, per-antenna NPE, second round | [docs/07_fiducial_proposal_npe.md](docs/07_fiducial_proposal_npe.md) |
| E4, E6, E8 | [docs/08_E4_E6_E8.md](docs/08_E4_E6_E8.md) |
| Protocol A | [docs/09_protocol_A.md](docs/09_protocol_A.md) |
| Results and MAP-fit showcase | [docs/10_results.md](docs/10_results.md) |
| Validation | [docs/11_validation.md](docs/11_validation.md) |
| Open points | [docs/12_open_points.md](docs/12_open_points.md) |

Short status report: [REPORT.md](REPORT.md).

## Layout

```
src/tabsim_sbi/
  geometry.py        ObservationGeometry; from_tabsim_zarr; circular_orbit; synthetic_geometry
  forward.py         coherency-matrix kernels (RFI Gram matrix, sky, gains, beam, noise)
  gains.py           gain parameterisation shared by simulator and calibration model
  simulator.py       SimConfig + Simulator (E1, E4, E6, E8)
  enhancements/      emitters (E1), sky (E4), receiver (E6), heavy_tail (E8)
  compression/       model (calibrator + gains + RFI), score, hardening, fiducial (MAP fit)
  inference/         mdn (JAX MDN), proposal (+ prior correction)
  protocols.py       Protocol A, run_protocol (two rounds), validate_blocks
  stress_test.py     MAP-only stress test per effect
  validation/        SBC and coverage (V1)
pipeline/            tab-sim configs and runs, calibration tests, showcase, figures
tests/
```
