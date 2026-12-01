"""Protocol A: calibrated gain posteriors from a calibrator scan with arbitrary RFI.

A :class:`ProtocolSpec` says what is inferred: which compression-model parameters
are interesting (``theta_idx``, the gain inducing points), how they are blocked (one
block per antenna), and how a value of theta becomes simulator input
(``theta_to_sim``). Everything else in the compression model (the RFI signal of each
modelled satellite) is a nuisance to harden against; everything else in the
simulator (E1, E4, E6, E8 and the noise) is latent. The two need not coincide --
the compression model's RFI nuisances have no counterpart in the simulator, whose
RFI comes from orbits, powers and beams -- and that is what makes this
simulation-based inference rather than a fit.

:func:`run_protocol`:

1. MAP fit of the compression model to the observed data -> phi* (and the Laplace
   covariance, the conventional answer) with Paper II's chi^2 gate.
2. Freeze phi*; build the score compressor and the hardener (CG solves once).
3. Draw theta from the prior (default). A proposal around the fit (inflated
   Laplace) is available, but a fit can pass the chi^2 gate and still be biased
   far beyond its Laplace errors -- receiver compression (E6) looks like a gain
   change -- and a proposal centred on it then truncates the posterior.
   Simulate in vmapped batches and compress.
4. Train one NPE per antenna on (theta_b, summary_b); evaluate at the observed
   summaries; correct from the proposal to the prior in closed form (SNPE-A).
5. Assemble a joint Gaussian: per-block posterior covariances on the diagonal,
   cross-block terms from the Laplace correlation.
6. Optionally (``rounds=2``) a second round of simulations from the first-round
   posterior, inflated, and the networks retrained on it: a prior-wide first round
   is coarse, and the second round concentrates the simulations where the
   posterior is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import jax
import jax.numpy as jnp
import numpy as np

from tabsim_sbi.compression.fiducial import FitResult
from tabsim_sbi.compression.hardening import Hardener
from tabsim_sbi.compression.model import CompressionModel
from tabsim_sbi.compression.score import ScoreCompressor, WhitenedModel
from tabsim_sbi.inference.mdn import WhitenedNPE, train_whitened_mdn
from tabsim_sbi.inference.proposal import GaussianProposal, correct_mixture, sample_mixture
from tabsim_sbi.simulator import Simulator


@dataclass
class ProtocolSpec:
    name: str
    model: CompressionModel
    simulator: Simulator
    theta_idx: np.ndarray  # indices into the compression model's phi
    blocks: List[np.ndarray]  # indices into phi, partitioning theta_idx
    theta_to_sim: Callable  # (key, theta) -> dict of Simulator.simulate kwargs


def protocol_a(simulator: Simulator, **model_kwargs) -> ProtocolSpec:
    """Calibrator: theta = all gain amplitude and phase inducing points, one block per antenna."""
    model = CompressionModel(simulator.geom, simulator.gains, **model_kwargs)
    return ProtocolSpec("A", model, simulator, model.index["gain"], model.theta_blocks(),
                        lambda key, theta: {"gain_z": theta})


# ----------------------------------------------------------------------------


@dataclass
class BlockPosterior:
    indices: np.ndarray  # into phi
    npe: WhitenedNPE  # trained on proposal-whitened theta and summaries
    samples: jnp.ndarray  # prior-corrected posterior samples (standardised units)
    n_clipped: int  # mixture components wider than their proposal: dropped from the correction (0 is healthy)

    @property
    def mean(self):
        return self.samples.mean(0)

    @property
    def cov(self):
        return jnp.atleast_2d(jnp.cov(self.samples.T))


@dataclass
class ProtocolResult:
    spec: ProtocolSpec
    fit: FitResult
    hardener: Hardener
    compressor: ScoreCompressor
    proposal: GaussianProposal  # the proposal of the final round
    theta_sims: jnp.ndarray
    summaries: jnp.ndarray
    s_obs: jnp.ndarray
    blocks: List[BlockPosterior] = field(default_factory=list)
    joint_mean: Optional[jnp.ndarray] = None
    joint_cov: Optional[jnp.ndarray] = None

    @property
    def map_theta(self):
        """The MAP gains (standardised units): the conventional fit."""
        return self.hardener.theta_star

    @property
    def laplace_cov(self):
        """The Laplace covariance of the MAP gains: the conventional error bars."""
        return self.hardener.cov


def compress_fn(compressor: ScoreCompressor, hardener: Hardener):
    """Data -> summaries (n_theta,), the same function for data and simulations."""
    if compressor.nu is None:
        return lambda d: hardener.qmle_from_residual(compressor.residual(d))
    return lambda d: hardener.qmle(compressor.score(d))


_BATCH_CACHE = {}


def _linear_batch(spec: ProtocolSpec):
    """Compiled simulate + Gaussian-score compression, one per spec.

    The frozen compression (theta*, the projection K, the fiducial model m*) is an
    argument rather than a closure, so later runs on the same spec reuse the compile.
    """
    key = id(spec)
    if key not in _BATCH_CACHE:
        from tabsim_sbi.compression.score import realify

        sigma = spec.model.sigma_c

        def one(k, th, theta_star, K, m_star):
            k1, k2 = jax.random.split(k)
            vis, _ = spec.simulator.simulate(k2, **spec.theta_to_sim(k1, th))
            return theta_star + K @ (realify(vis[..., 0] / sigma) - m_star)

        _BATCH_CACHE[key] = (spec, jax.jit(jax.vmap(one, in_axes=(0, 0, None, None, None))))
    return _BATCH_CACHE[key][1]


def simulate_summaries(key, spec: ProtocolSpec, compress, proposal: GaussianProposal, n_sims: int, batch_size: int = 64,
                       linear=None):
    """Draw theta from the proposal, simulate and compress. Returns (theta, summaries).

    ``linear=(theta_star, K, m_star)`` takes the cached fast path for the Gaussian score.
    """
    k_theta, k_sim = jax.random.split(key)
    theta = proposal.sample(k_theta, n_sims)
    keys = jax.random.split(k_sim, n_sims)

    if linear is not None:
        run = _linear_batch(spec)
        out = [run(keys[i : i + batch_size], theta[i : i + batch_size], *linear) for i in range(0, n_sims, batch_size)]
        return theta, jnp.concatenate(out)

    def one(k, th):
        k1, k2 = jax.random.split(k)
        vis, _ = spec.simulator.simulate(k2, **spec.theta_to_sim(k1, th))
        return compress(vis[..., 0])

    run = jax.jit(jax.vmap(one))
    out = [run(keys[i : i + batch_size], theta[i : i + batch_size]) for i in range(0, n_sims, batch_size)]
    return theta, jnp.concatenate(out)


def _linear_args(compressor: ScoreCompressor, hardener: Hardener):
    return None if compressor.nu is not None else (hardener.theta_star, hardener.K, compressor.m_star)


_FITTER_CACHE = {}


def _fitter(spec: ProtocolSpec, wm: WhitenedModel, fit_kwargs: Optional[dict]):
    from tabsim_sbi.compression.fiducial import MapFitter

    key = (id(spec), tuple(sorted((fit_kwargs or {}).items())))
    if key not in _FITTER_CACHE:
        _FITTER_CACHE[key] = (spec, MapFitter(wm.m, **(fit_kwargs or {})))
    return _FITTER_CACHE[key][1]


def run_protocol(
    key,
    spec: ProtocolSpec,
    d_obs,
    *,
    n_sims: int = 2000,
    nu: Optional[float] = None,
    proposal: str = "prior",
    proposal_inflate: float = 2.0,
    n_post: int = 2000,
    fit_kwargs: Optional[dict] = None,
    mdn_kwargs: Optional[dict] = None,
    batch_size: int = 64,
    rounds: int = 2,
    round2_frac: float = 0.5,
    round2_inflate: float = 2.0,
) -> ProtocolResult:
    """Run the protocol on observed visibilities ``d_obs`` (n_time, n_bl).

    ``nu`` selects the Student-t score (robust weights) instead of the Gaussian one.
    ``proposal`` is the first round's: ``"prior"``, ``"laplace"`` (around the fit) or
    ``"auto"`` (Laplace if the fit passes the gate, else prior). ``rounds=2`` spends ``round2_frac`` of the simulations on a second round drawn from
    the first-round posterior (inflated by ``round2_inflate``); the networks are then
    retrained on the second round and corrected for its proposal.
    """
    k_init, k_sims, k_npe, k_sims2, k_npe2 = jax.random.split(key, 5)
    model = spec.model

    # 1. Fiducial: the MAP fit (the fitter is compiled once per spec)
    wm = WhitenedModel(model.mu, model.sigma_c)
    fit = _fitter(spec, wm, fit_kwargs).fit(wm.y(d_obs), model.init_params(k_init))
    phi_star = fit.phi

    # 2. Frozen compression
    compressor = ScoreCompressor(wm, phi_star, nu=nu)
    hardener = Hardener(wm.m, phi_star, spec.theta_idx, spec.blocks)
    compress = compress_fn(compressor, hardener)
    s_obs = compress(d_obs)

    # 3. Simulations. A proposal centred on a biased fit can exclude the truth, which
    # breaks validity, not just optimality; the gate does not catch every bias (E6
    # passes it), so the default is the prior and the second round concentrates.
    if proposal == "prior" or (proposal == "auto" and not fit.passed):
        prop = GaussianProposal.prior(spec.theta_idx.size)
    elif proposal in ("auto", "laplace"):
        prop = GaussianProposal.around_fit(hardener.theta_star, hardener.cov, proposal_inflate)
    else:
        raise ValueError(f"unknown proposal {proposal!r}")
    linear = _linear_args(compressor, hardener)
    n1 = n_sims if rounds == 1 else int(round(n_sims * (1.0 - round2_frac)))
    theta, summ = simulate_summaries(k_sims, spec, compress, prop, n1, batch_size, linear=linear)

    # 4. Per-block NPE with prior correction, 5. joint Gaussian assembly
    blocks = _fit_blocks(k_npe, spec, hardener, theta, summ, s_obs, prop, n_post, mdn_kwargs)
    joint_mean, joint_cov = assemble_joint(blocks, hardener)

    if rounds == 2:
        # Second round from the first-round posterior, inflated so that it is broad
        # compared with the posterior it seeds. The networks are retrained on the
        # second-round simulations alone and corrected for that Gaussian proposal in
        # closed form (SNPE-A). Mixing in the prior-wide first round instead would
        # make the proposal a mixture, which has no closed-form correction.
        n_t = spec.theta_idx.size
        cov2 = round2_inflate**2 * joint_cov + 1e-9 * jnp.eye(n_t)
        prop = GaussianProposal(joint_mean, cov2)
        theta, summ = simulate_summaries(k_sims2, spec, compress, prop, n_sims - n1, batch_size, linear=linear)
        blocks = _fit_blocks(k_npe2, spec, hardener, theta, summ, s_obs, prop, n_post, mdn_kwargs)
        joint_mean, joint_cov = assemble_joint(blocks, hardener)
    elif rounds != 1:
        raise ValueError("rounds must be 1 or 2")

    result = ProtocolResult(spec, fit, hardener, compressor, prop, theta, summ, s_obs, blocks)
    result.joint_mean, result.joint_cov = joint_mean, joint_cov
    return result


def _fit_blocks(key, spec, hardener, theta, summ, s_obs, prop, n_post, mdn_kwargs):
    """One NPE per block on (theta_b, summary_b), sampled at the observed summary, corrected to the prior."""
    blocks = []
    for k, (b_idx, b_pos) in zip(jax.random.split(key, len(spec.blocks)), zip(spec.blocks, hardener.blocks)):
        k_train, k_samp = jax.random.split(k)
        marg = prop.marginal(jnp.asarray(b_pos))
        npe = train_whitened_mdn(k_train, theta[:, b_pos], summ[:, b_pos], marg.mean, marg.cov, **(mdn_kwargs or {}))
        logw, mu, cov = npe.mixture(s_obs[b_pos])
        n_clipped = 0
        if not marg.is_prior:
            logw, mu, cov, n_clipped = correct_mixture(logw, mu, cov, marg)
        samples = sample_mixture(k_samp, logw, mu, cov, n_post)
        blocks.append(BlockPosterior(np.asarray(b_idx), npe, samples, n_clipped))
    return blocks


def validate_blocks(key, result: ProtocolResult, n_test: int = 200, n_post: int = 200, batch_size: int = 64):
    """V1 on held-out simulations from the same proposal.

    The per-block NPEs are amortised over the proposal region, so fresh proposal
    draws test them directly (before the prior correction, which is exact given a
    calibrated q). Returns per block: SBC rank p-values per dimension and the
    expected-coverage curve.
    """
    from tabsim_sbi.validation import calibration as v1

    spec, h = result.spec, result.hardener
    compress = compress_fn(result.compressor, h)
    k_sim, k_val = jax.random.split(key)
    theta, summ = simulate_summaries(k_sim, spec, compress, result.proposal, n_test, batch_size,
                                     linear=_linear_args(result.compressor, h))
    out = []
    for k, bp, pos in zip(jax.random.split(k_val, len(result.blocks)), result.blocks, h.blocks):
        sample = lambda kk, s, n, npe=bp.npe: npe.sample(kk, s, n)
        k1, k2 = jax.random.split(k)
        ranks = v1.sbc_ranks(k1, sample, theta[:, pos], summ[:, pos], n_post)
        levels = v1.credibility_levels(k2, sample, bp.npe.log_prob, theta[:, pos], summ[:, pos], n_post)
        grid, cov = v1.coverage_curve(levels)
        out.append({"rank_pvalues": v1.rank_uniformity_pvalues(ranks, n_post), "coverage_grid": grid, "coverage": cov,
                    "levels": levels})
    return out


def assemble_joint(blocks: List[BlockPosterior], hardener: Hardener):
    """Block posteriors on the diagonal; cross-block terms from the Laplace correlation.

    ``Sigma_bc = D_b^1/2 R^L_bc D_c^1/2`` with ``R^L`` the Laplace correlation
    whitened per block (``R^L_bc = C_bb^-1/2 C_bc C_cc^-1/2``) and ``D_b`` the
    block posterior covariance. Exact when every block posterior equals its
    Laplace approximation; otherwise an approximation.
    """
    def msqrt(A, inv=False):
        w, V = jnp.linalg.eigh(0.5 * (A + A.T))
        w = jnp.clip(w, 1e-300)
        return (V * (w ** (-0.5 if inv else 0.5))) @ V.T

    n = hardener.theta_idx.size
    mean = jnp.zeros(n)
    cov = jnp.zeros((n, n))
    C = hardener.cov
    for bp, pb in zip(blocks, hardener.blocks):
        mean = mean.at[pb].set(bp.mean)
    for bp, pb in zip(blocks, hardener.blocks):
        Db = msqrt(bp.cov)
        Cb = msqrt(C[jnp.ix_(pb, pb)], inv=True)
        for bq, pq in zip(blocks, hardener.blocks):
            Dq = msqrt(bq.cov)
            Cq = msqrt(C[jnp.ix_(pq, pq)], inv=True)
            cov = cov.at[jnp.ix_(pb, pq)].set(Db @ Cb @ C[jnp.ix_(pb, pq)] @ Cq @ Dq)
    return mean, 0.5 * (cov + cov.T)
