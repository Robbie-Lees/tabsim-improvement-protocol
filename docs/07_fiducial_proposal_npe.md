# Step 6 — Fiducial, proposal, block-wise NPE and assembly

## Fiducial (protocol §3.4)

[`compression/fiducial.py`](../src/tabsim_sbi/compression/fiducial.py) minimises
`½‖y − m(φ)‖² + ½‖φ‖²` with a short Adam warm-up, then Levenberg–Marquardt Gauss–Newton steps whose
linear solves are matrix-free CG with the same `JᵀJ + (1+λ)I` operator the hardening uses. On these
least-squares problems GN converges in tens of iterations, where Paper II's first-order fits take
~2000 steps.

Two practical points the protocol does not mention:

* **The RFI term is bilinear in `A`** (`A_p A*_q`), so `A = 0` is a saddle point with zero
  gradient. `CompressionModel.init_params` starts the RFI parameters at small random values.
* **The χ² gate** (Paper II: χ² per real data point < 1.1) is computed against thermal σ. Every
  one of E1, E6 and E8 can fail it on its own: unmodelled RFI leaves structured residuals,
  compression leaves a gain-like dip the model fits only partly, and Student-t noise has variance
  `ν/(ν−2)` times thermal. When the gate fails, the fit is not trusted as a proposal centre (below).
* `MapFitter` compiles once per model and takes the data as an argument. Building new jitted
  closures per call recompiled for every simulation, and on CPU one such compile took ~2 h.

## Proposal and prior correction (protocol §3.4 item 3)

[`inference/proposal.py`](../src/tabsim_sbi/inference/proposal.py). An NPE trained on draws from a
proposal `p̃(θ)` learns `q(θ|t) ∝ p(t|θ) p̃(θ)`; the posterior under the actual prior `p = N(0, I)`
(standardised coordinates) is `q p / p̃`.

**The first round uses the prior** (`proposal="prior"`, the default). The protocol proposes
`N(θ*, s²C)` around the fit, with `C` the Laplace covariance. That costs validity, not just
optimality, whenever the fit is biased beyond its Laplace errors, because the proposal then
excludes the truth. The χ² gate was meant to catch this, but it does not catch every bias: under
receiver compression (E6) the fit passes the gate (χ² ≈ 0.97) while its Laplace error bars are
too small by a factor ~1.8 in rms z, because compression looks to the model like a gain change.
On that scan a Laplace-centred first round truncated the posterior in every antenna block.
`proposal="laplace"` and `"auto"` (Laplace if the gate passes, else prior) remain available.

**A second, sequential round recovers the efficiency** (`rounds=2`, the default). Half the
simulations go to the first round; the assembled first-round posterior, inflated 2× in width, is
the proposal for the second half. The networks are retrained on the second round alone and
corrected for its Gaussian proposal, as in SNPE-A (Papamakarios & Murray 2016).

**The correction is done in closed form.** For a Gaussian-mixture `q` and a Gaussian proposal
`N(m, S)`, each component `N(μ_k, Σ_k)` times `N(0, I)/N(m, S)` is Gaussian, with precision
`I + Λ_k` where `Λ_k = Σ_k⁻¹ − S⁻¹` is the likelihood precision the network learned, and the
mixture weights pick up each component's normalising constant (`correct_mixture`; tested against
the conjugate posterior). A component wider than the proposal in some direction has a negative
`Λ_k` there: the network is extrapolating, and the component has no valid correction. Such
components are dropped while others remain, and counted (`BlockPosterior.n_clipped`; 0 is
healthy); only if every component of a block is affected are the negative directions clipped to the
prior. Keeping a clipped component is not an option: its normalising constant no longer matches its
shape, and on one showcase antenna a component with weight 0.00 before the correction took all
of it after, leaving that antenna's posterior as wide as the prior.

Two approaches were tried first and dropped:

* *Sampling-importance-resampling* of `q`-samples with weights `p/p̃`. Exact in the limit, but the
  weight grows like `exp(θᵀ(S⁻¹ − I)θ / 2)` when the proposal is narrower than the prior, so a few
  draws in the network's tails take all the weight. In the first full test batch the effective
  sample size was 1 on most scans and several antenna posteriors collapsed to a point.
* *Training on both rounds* with the defensive mixture of their proposals as `p̃`. A mixture
  proposal has no closed-form correction, and with resampling it gave effective sample sizes as
  low as 69 and over-wide posteriors.

## Block-wise NPE (protocol §3.5)

[`inference/mdn.py`](../src/tabsim_sbi/inference/mdn.py): a Gaussian mixture density network in pure
JAX, trained by maximum likelihood with early stopping. **Each block is whitened by its proposal
before training** (`train_whitened_mdn`): `θ' = L⁻¹(θ − m)` with `S = LLᵀ`, and the same map on the
summaries, which are quasi-maximum-likelihood estimates in θ units. Without it, the networks
missed the strong within-block correlations of a Laplace or round-2 proposal (−0.7 between the
two inducing points of one gain curve) and came out wider than the proposal in the correlated
direction. Per-block problems are 2–6 dimensional, the
regime where Alsing & Wandelt report convergence in 10²–10³ simulations, and MDNs are what pydelfi
uses there. No torch dependency. Any estimator exposing `sample(key, s, n)` and `log_prob(θ, s)`
(e.g. from `sbi` or `ltu-ili`) can replace it. Verified to recover a conjugate Gaussian posterior.

Each block's NPE is conditioned on that block's hardened summary only; all θ are drawn jointly from
the proposal, so every NPE marginalises over the other blocks.

## Assembly

[`protocols.assemble_joint`](../src/tabsim_sbi/protocols.py): per-block posterior covariances `D_b`
on the diagonal, and cross-block terms from the Laplace correlation whitened per block,
`Σ_bc = D_b^½ C_bb^-½ C_bc C_cc^-½ D_c^½`. This is exact when every block posterior equals its
Laplace approximation and approximate otherwise. The joint posterior then goes to the GP gain
interpolation for the target scans (protocol Step A4), which is outside this repository.

## The runner

[`protocols.run_protocol(key, spec, d_obs, n_sims=..., rounds=2, nu=...)`](../src/tabsim_sbi/protocols.py)
does fit → frozen compressor and hardener → proposal → vmapped simulate+compress in batches →
per-block NPE + closed-form prior correction → assembly → second round. Simulation and Gaussian-score compression are one
compiled function per specification, with the frozen compression passed as arguments, so later
scans of the same observation reuse the compile. The result carries the conventional answer too:
`result.map_theta` and `result.laplace_cov` are the MAP fit and its Laplace covariance.
`validate_blocks` runs V1 on held-out proposal simulations.
