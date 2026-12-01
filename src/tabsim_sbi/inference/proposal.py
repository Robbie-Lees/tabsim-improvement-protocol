"""Gaussian simulation proposals, and the correction from proposal to prior.

Simulations are drawn from a Gaussian ``p~(theta) = N(m, S)``: the prior, the
Laplace approximation around the fit (inflated), or a first-round posterior
(inflated). An NPE trained on proposal draws estimates
``q(theta | t) ~ p(t | theta) p~(theta)``; the posterior under the actual prior
``p = N(0, I)`` (standardised coordinates) is ``q p / p~``.

For a Gaussian-mixture ``q`` (the MDN) that product is again a Gaussian mixture
and is computed in closed form, as in SNPE-A (Papamakarios & Murray 2016):
:func:`correct_mixture`. Importance resampling of ``q``-samples with weights
``p / p~`` (:func:`sir_correct`) is exact in the limit but degenerates when the
proposal is narrower than the prior: the weight grows like
``exp(theta^T (S^-1 - I) theta / 2)``, so a few draws in the network's tails
take all the weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


def _mvn_logpdf(x, mean, cov):
    L = jnp.linalg.cholesky(cov)
    z = jax.scipy.linalg.solve_triangular(L, (x - mean).T, lower=True).T
    return -0.5 * jnp.sum(z**2, -1) - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * mean.shape[0] * jnp.log(2 * jnp.pi)


@dataclass
class GaussianProposal:
    mean: jnp.ndarray
    cov: jnp.ndarray
    is_prior: bool = False  # N(0, I): the NPE output is already the posterior

    @classmethod
    def prior(cls, n):
        return cls(jnp.zeros(n), jnp.eye(n), True)

    @classmethod
    def around_fit(cls, theta_star, laplace_cov, inflate=2.0):
        return cls(jnp.asarray(theta_star), inflate**2 * jnp.asarray(laplace_cov))

    def sample(self, key, n):
        return jax.random.multivariate_normal(key, self.mean, self.cov, (n,))

    def log_prob(self, theta):
        return _mvn_logpdf(theta, self.mean, self.cov)

    def marginal(self, idx):
        return GaussianProposal(self.mean[idx], self.cov[jnp.ix_(idx, idx)], self.is_prior)


def standard_normal_logpdf(theta):
    return -0.5 * jnp.sum(theta**2, -1) - 0.5 * theta.shape[-1] * jnp.log(2 * jnp.pi)


def sir_correct(key, samples, log_prior, log_proposal, n_out):
    """Resample proposal-posterior samples to the prior-posterior. Returns (samples, ess)."""
    logw = log_prior - log_proposal
    w = jnp.exp(logw - jax.scipy.special.logsumexp(logw))
    ess = 1.0 / jnp.sum(w**2)
    idx = jax.random.choice(key, samples.shape[0], (n_out,), p=w)
    return samples[idx], ess


def correct_mixture(logw, mu, cov, proposal: GaussianProposal):
    """Closed-form ``q(theta|t) p(theta) / p~(theta)`` for a Gaussian mixture ``q``, prior ``N(0, I)``.

    ``logw`` (K,), ``mu`` (K, D), ``cov`` (K, D, D): the mixture at the observed
    summary. Each component times ``N(0, I) / N(m, S)`` is Gaussian with precision
    ``I + Lambda_k``, where ``Lambda_k = Sigma_k^-1 - S^-1`` is the likelihood
    precision the network learned. A component wider than the proposal in some
    direction (the network extrapolating) has a negative ``Lambda_k`` there and no
    valid correction. Such components are dropped while others remain; only if
    every component is affected are the negative eigenvalues clipped to zero
    (no information beyond the prior in that direction). Clipping a component but
    keeping it is not an option: its normalising constant then no longer matches
    its shape, and it can take all the weight.

    Returns the corrected ``(logw, mu, cov)`` and the number of affected components.
    """
    D = mu.shape[-1]
    eye = jnp.eye(D)
    S_inv = jnp.linalg.inv(proposal.cov)
    m = proposal.mean
    Sig_inv = jnp.linalg.inv(cov)
    Lam = Sig_inv - S_inv
    ev, V = jnp.linalg.eigh(0.5 * (Lam + jnp.swapaxes(Lam, -1, -2)))
    bad = jnp.any(ev < 0.0, axis=-1)
    n_clipped = int(jnp.sum(bad))
    keep = (ev > 0.0).astype(ev.dtype)
    Lam = jnp.einsum("kij,kj,klj->kil", V, ev * keep, V)
    P = eye + Lam
    # The learned likelihood's linear term, projected on the same directions as its precision
    h = jnp.einsum("kij,kj->ki", Sig_inv, mu) - S_inv @ m
    h = jnp.einsum("kij,kj,klj,kl->ki", V, keep, V, h)
    cov_new = jnp.linalg.inv(P)
    cov_new = 0.5 * (cov_new + jnp.swapaxes(cov_new, -1, -2))
    mu_new = jnp.einsum("kij,kj->ki", cov_new, h)
    logdet = lambda A: jnp.linalg.slogdet(A)[1]
    # log of the integral of N(mu_k, Sigma_k) N(0, I) / N(m, S) over theta
    log_z = (-0.5 * jnp.einsum("ki,kij,kj->k", mu, Sig_inv, mu) - 0.5 * logdet(cov)
             + 0.5 * m @ S_inv @ m + 0.5 * logdet(proposal.cov)
             + 0.5 * jnp.einsum("ki,ki->k", h, mu_new) - 0.5 * logdet(P))
    logw_new = logw + log_z
    if n_clipped < logw.shape[0]:
        logw_new = jnp.where(bad, -jnp.inf, logw_new)
    return jax.nn.log_softmax(logw_new), mu_new, cov_new, n_clipped


def sample_mixture(key, logw, mu, cov, n):
    """n draws from the Gaussian mixture (logw (K,), mu (K, D), cov (K, D, D))."""
    kc, kz = jax.random.split(key)
    comp = jax.random.categorical(kc, logw, shape=(n,))
    L = jnp.linalg.cholesky(cov)
    z = jax.random.normal(kz, (n, mu.shape[-1]))
    return mu[comp] + jnp.einsum("nij,nj->ni", L[comp], z)


def mixture_log_prob(theta, logw, mu, cov):
    """log density of the Gaussian mixture at theta (n, D)."""
    comp = jax.vmap(lambda m, c: _mvn_logpdf(theta, m, c))(mu, cov)  # (K, n)
    return jax.scipy.special.logsumexp(logw[:, None] + comp, axis=0)
