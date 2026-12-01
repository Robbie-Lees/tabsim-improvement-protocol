"""V1 calibration utilities and the MAP stress-test harness."""

import jax
import jax.numpy as jnp
import numpy as np

from tabsim_sbi import SimConfig, Simulator
from tabsim_sbi.stress_test import run_map_stress
from tabsim_sbi.validation import calibration as v1


def test_sbc_ranks_uniform_for_exact_posterior():
    s = 0.5
    theta = jax.random.normal(jax.random.PRNGKey(3), (400, 1))
    x = theta + s * jax.random.normal(jax.random.PRNGKey(4), (400, 1))
    pv = s**2 / (1 + s**2)
    sample = lambda k, xo, n: xo / (1 + s**2) + np.sqrt(pv) * jax.random.normal(k, (n, 1))
    ranks = v1.sbc_ranks(jax.random.PRNGKey(5), sample, theta, x, n_post=99)
    assert v1.rank_uniformity_pvalues(ranks, 99)[0] > 0.001
    logp = lambda th, xo: -0.5 * jnp.sum((th - xo / (1 + s**2)) ** 2, -1) / pv
    lv = v1.credibility_levels(jax.random.PRNGKey(6), sample, logp, theta, x, n_post=400)
    grid, cov = v1.coverage_curve(lv)
    np.testing.assert_allclose(cov, grid, atol=0.08)


def test_map_stress_harness_runs(geom, gp):
    base = Simulator(geom, gp, SimConfig())
    out = run_map_stress(jax.random.PRNGKey(7), base, {"V0": SimConfig(), "E8": SimConfig(student_nu=3.0)}, n_sims=2,
                         model_kwargs={"n_int_model": 4}, fit_kwargs={"n_adam": 100, "n_gn": 15})
    for name in ("V0", "E8"):
        assert 0.0 <= out[name]["convergence_rate"] <= 1.0
        assert np.isfinite(out[name]["phase_err_deg"]) and np.isfinite(out[name]["rms_z"])
