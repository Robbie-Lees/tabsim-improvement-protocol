"""E4, E6, E8 behave as specified, and all four effects compose in the simulator."""

import jax
import jax.numpy as jnp
import numpy as np

from tabsim_sbi import SimConfig, Simulator
from tabsim_sbi.enhancements import heavy_tail as e8
from tabsim_sbi.enhancements import receiver as e6
from tabsim_sbi.enhancements.sky import FaintSkyConfig, power_law_fluxes, sample_faint_sky


def test_power_law_fluxes_in_range_and_slope():
    S = power_law_fluxes(jax.random.PRNGKey(2), (200_000,), 0.01, 1.0, 1.6)
    assert float(S.min()) >= 0.01 and float(S.max()) <= 1.0
    h, e = np.histogram(np.log10(S), bins=10)
    slope = np.polyfit(0.5 * (e[1:] + e[:-1]), np.log10(h), 1)[0]
    np.testing.assert_allclose(slope, 1 - 1.6, atol=0.05)  # dN/dlogS ~ S^(1-alpha)


def test_faint_sky_count_is_poisson_and_masked():
    cfg = FaintSkyConfig(rate=10.0, n_max=40, r_min_deg=1.0, r_max_deg=3.0)
    counts = []
    for k in jax.random.split(jax.random.PRNGKey(3), 300):
        I, lmn, sig = sample_faint_sky(k, cfg)
        counts.append(int(jnp.sum(I[:, 0] > 0)))
        r = jnp.rad2deg(jnp.arcsin(jnp.linalg.norm(lmn[:, :2], axis=-1)))
        assert float(r.min()) >= 0.999 and float(r.max()) <= 3.001
    np.testing.assert_allclose(np.mean(counts), 10.0, rtol=0.1)


def test_faint_sky_changes_only_the_sky(geom, gp):
    z = jnp.zeros(gp.n_params)
    key = jax.random.PRNGKey(4)
    v0, a0 = Simulator(geom, gp, SimConfig(noise="none")).simulate(key, z)
    v1, a1 = Simulator(geom, gp, SimConfig(noise="none", faint_sky=FaintSkyConfig(rate=10.0, n_max=20))).simulate(key, z)
    np.testing.assert_allclose(a1["vis_rfi"], a0["vis_rfi"])
    assert float(jnp.max(jnp.abs(a1["vis_ast"] - a0["vis_ast"]))) > 1e-3


def test_compression_is_unity_without_signal():
    np.testing.assert_allclose(e6.compression_factor(jnp.array([420.0]), 1e4, 420.0), 1.0)
    assert float(e6.compression_factor(jnp.array([2000.0]), 1e4, 420.0)[0]) < 1.0


def test_compression_scales_visibilities_by_cp_cq(geom, gp):
    z = jnp.zeros(gp.n_params)
    key = jax.random.PRNGKey(5)
    v0, aux = Simulator(geom, gp, SimConfig(noise="none")).simulate(key, z)
    v1, _ = Simulator(geom, gp, SimConfig(noise="none", P_sat=800.0)).simulate(key, z)
    c = e6.compression_factor(aux["total_power"], 800.0, geom.SEFD[0])  # (t, f, p)
    cc = (c[..., geom.a1] * c[..., geom.a2]).transpose(0, 2, 1)
    np.testing.assert_allclose(v1, v0 * cc, rtol=1e-12)
    assert float(jnp.min(cc)) < 1.0


def test_student_t_scale_variance():
    s = e8.student_t_scale(jax.random.PRNGKey(6), (400_000,), 6.0)
    np.testing.assert_allclose(jnp.mean(s**2), 6.0 / 4.0, rtol=0.03)


def test_all_four_effects_finite_jittable_and_vmappable(geom, gp):
    cfg = SimConfig(
        Pv_log10_sigma=0.2, tle_sigma_rtn=(40.0, 180.0, 50.0), tle_drift_rtn=(0.1, 1.0, 0.1),
        unmodelled_prob=0.5, unmodelled_log10_Pv=(-7.0, -5.0), n_random_sat=3, random_sat_prob=0.7,
        n_ground=2, faint_sky=FaintSkyConfig(rate=5.0, n_max=16, r_max_deg=2.0, extended_frac=0.3),
        P_sat_log10=(3.0, 4.0), student_log10_nu=(0.5, 1.5),
    )
    sim = Simulator(geom, gp, cfg)
    keys = jax.random.split(jax.random.PRNGKey(7), 3)
    zs = jax.random.normal(jax.random.PRNGKey(8), (3, gp.n_params))
    vis, aux = jax.jit(jax.vmap(sim.simulate))(keys, zs)
    assert vis.shape == (3, geom.n_time, geom.n_bl, geom.n_freq)
    assert np.all(np.isfinite(np.asarray(vis)))
    assert not np.allclose(vis[0], vis[1])
