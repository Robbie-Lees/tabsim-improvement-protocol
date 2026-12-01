"""Density estimation, prior correction, and Protocol A end to end."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tabsim_sbi import GainParameterisation, SimConfig, Simulator, synthetic_geometry
from tabsim_sbi.enhancements.sky import FaintSkyConfig
from tabsim_sbi.inference import GaussianProposal, sir_correct, standard_normal_logpdf, train_mdn
from tabsim_sbi.protocols import protocol_a, run_protocol


def test_mdn_recovers_conjugate_gaussian_posterior():
    key = jax.random.PRNGKey(0)
    N, s = 4000, 0.5
    theta = jax.random.normal(key, (N, 2))
    x = theta + s * jax.random.normal(jax.random.PRNGKey(1), (N, 2))
    mdn = train_mdn(jax.random.PRNGKey(2), theta, x, n_components=2, n_steps=3000)
    x0 = jnp.array([0.8, -0.4])
    samp = mdn.sample(jax.random.PRNGKey(3), x0, 20_000)
    post_var = s**2 / (1 + s**2)
    np.testing.assert_allclose(samp.mean(0), x0 / (1 + s**2), atol=0.05)
    np.testing.assert_allclose(samp.std(0), np.sqrt(post_var), rtol=0.1)


def test_sir_corrects_proposal_to_prior():
    """Likelihood N(x; theta, s^2); proposal N(m, v); target prior N(0, 1)."""
    s, x, m, v = 0.6, 1.2, 0.5, 2.0**2
    prec_q = 1 / s**2 + 1 / v
    mean_q = (x / s**2 + m / v) / prec_q
    q = mean_q + jax.random.normal(jax.random.PRNGKey(0), (100_000, 1)) / np.sqrt(prec_q)
    prop = GaussianProposal(jnp.array([m]), jnp.array([[v]]))
    out, ess = sir_correct(jax.random.PRNGKey(1), q, standard_normal_logpdf(q), prop.log_prob(q), 50_000)
    prec_p = 1 / s**2 + 1
    np.testing.assert_allclose(out.mean(), (x / s**2) / prec_p, atol=0.02)
    np.testing.assert_allclose(out.std(), 1 / np.sqrt(prec_p), rtol=0.03)
    assert ess > 10_000


def test_mixture_correction_is_q_times_prior_over_proposal():
    from tabsim_sbi.inference import correct_mixture, mixture_log_prob, sample_mixture

    # Conjugate case: likelihood N(x; theta, R); q is the posterior under the proposal.
    R = jnp.array([[0.04, 0.01], [0.01, 0.09]])
    x = jnp.array([0.7, -0.4])
    prop = GaussianProposal(jnp.array([0.5, -0.2]), jnp.array([[0.3, 0.05], [0.05, 0.5]]))
    Ri, Si = jnp.linalg.inv(R), jnp.linalg.inv(prop.cov)
    cq = jnp.linalg.inv(Ri + Si)
    mq = cq @ (Ri @ x + Si @ prop.mean)
    logw, mu, cov, n_clip = correct_mixture(jnp.zeros(1), mq[None], cq[None], prop)
    cp = jnp.linalg.inv(Ri + jnp.eye(2))
    np.testing.assert_allclose(cov[0], cp, rtol=1e-10)
    np.testing.assert_allclose(mu[0], cp @ Ri @ x, rtol=1e-10)
    assert n_clip == 0
    # Two components: the corrected density is q p / p~ up to a constant.
    lw = jnp.log(jnp.array([0.3, 0.7]))
    mus = jnp.array([[0.2, 0.1], [0.6, -0.5]])
    covs = jnp.array([[[0.05, 0.0], [0.0, 0.08]], [[0.1, 0.02], [0.02, 0.06]]])
    lw2, mu2, cov2, _ = correct_mixture(lw, mus, covs, prop)
    th = sample_mixture(jax.random.PRNGKey(0), lw, mus, covs, 50)
    diff = (mixture_log_prob(th, lw2, mu2, cov2)
            - (mixture_log_prob(th, lw, mus, covs) + standard_normal_logpdf(th) - prop.log_prob(th)))
    np.testing.assert_allclose(diff, diff[0], atol=1e-9)
    # A component wider than the proposal is dropped while others remain ...
    lw4, _, _, n4 = correct_mixture(jnp.log(jnp.array([0.01, 0.99])), mus, jnp.stack([2.0 * prop.cov, covs[1]]), prop)
    assert n4 == 1 and float(jnp.exp(lw4[0])) == 0.0
    # ... and clipped to the prior in that direction when it is the only one.
    _, _, cov3, n3 = correct_mixture(jnp.zeros(1), jnp.zeros((1, 2)), 2.0 * prop.cov[None], prop)
    assert n3 == 1
    np.testing.assert_allclose(cov3[0], jnp.eye(2), atol=1e-10)


@pytest.fixture(scope="module")
def tiny():
    g = synthetic_geometry(n_ant=4, n_time=16, n_int=4, sat_offsets_deg=(4.0,), ast_I=(8.0,), seed=5)
    gp = GainParameterisation(g.times, g.n_ant, n_g=1, sigma_amp=0.1, sigma_phase=0.3)
    return g, gp


@pytest.mark.slow
def test_protocol_a_end_to_end(tiny):
    g, gp = tiny
    sim = Simulator(g, gp, SimConfig(tle_sigma_rtn=(40.0, 180.0, 50.0), n_random_sat=1, random_sat_prob=0.5,
                                     faint_sky=FaintSkyConfig(rate=3.0, n_max=8), P_sat_log10=(3.5, 4.5),
                                     student_log10_nu=(0.7, 1.5)))
    spec = protocol_a(sim, n_int_model=4)
    z_true = jax.random.normal(jax.random.PRNGKey(10), (gp.n_params,))
    d = sim.simulate(jax.random.PRNGKey(11), z_true)[0][..., 0]
    res = run_protocol(jax.random.PRNGKey(12), spec, d, n_sims=600, n_post=500, rounds=2,
                       mdn_kwargs={"n_steps": 1500, "n_components": 2})
    assert len(res.blocks) == g.n_ant
    assert res.summaries.shape == (300, spec.theta_idx.size)  # the networks are trained on round 2 only (SNPE-A)
    assert np.all(np.isfinite(np.asarray(res.joint_cov)))
    # The truth sits within a generous band of the posterior.
    sd = np.sqrt(np.diag(np.asarray(res.joint_cov)))
    z = (np.asarray(res.joint_mean) - np.asarray(z_true)) / sd
    assert np.all(np.abs(z) < 5.0), z
    for b in res.blocks:  # healthy, non-degenerate block posteriors
        assert b.n_clipped == 0
        assert np.all(np.asarray(jnp.std(b.samples, axis=0)) > 1e-3)
    # The conventional answer is exposed alongside the SBI one
    assert res.map_theta.shape == res.joint_mean.shape
    assert res.laplace_cov.shape == res.joint_cov.shape


def test_model_and_simulator_agree_on_shapes_and_gradients(tiny):
    g, gp = tiny
    spec = protocol_a(Simulator(g, gp, SimConfig()), n_int_model=2)
    z = jax.random.normal(jax.random.PRNGKey(0), (spec.theta_idx.size,))
    vis, _ = spec.simulator.simulate(jax.random.PRNGKey(1), **spec.theta_to_sim(jax.random.PRNGKey(2), z))
    mu = spec.model.mu(jnp.zeros(spec.model.dim))
    assert mu.shape == vis[..., 0].shape
    grad = jax.grad(lambda p: jnp.sum(jnp.abs(spec.model.mu(p)) ** 2))(spec.model.init_params(jax.random.PRNGKey(3)))
    assert np.all(np.isfinite(np.asarray(grad)))
    cal, rfi = spec.model.mu_parts(jnp.zeros(spec.model.dim))
    np.testing.assert_allclose(cal + rfi, mu, rtol=1e-12)
