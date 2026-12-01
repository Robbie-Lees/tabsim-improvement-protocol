"""The enhanced simulator for calibrator scans: fixed geometry + stochastic layers E1, E4, E6, E8.

``Simulator.simulate(key, gain_z)`` is a pure function: jit it, vmap it over keys
and parameters, run it on a GPU. With every enhancement off (the default
:class:`SimConfig`) it reproduces tab-sim 0.1.0's model,

    V_pq = g_p (V_ast + V_rfi)_pq conj(g_q) + n_pq,   n i.i.d., std SEFD / sqrt(2 M) per component,

which is validation V0 at the simulator level (``tests/test_forward.py`` and,
on a real run, ``tests/test_zarr_parity.py``).

Order of operations:

1. RFI sources (E1): the modelled satellites (optionally with an uncertain
   power and TLE position errors), catalogue satellites the model leaves out
   (the geometry's pool), unknown satellites on random orbits, and ground
   transmitters. Each gets the Airy beam and near-field fringe phase of tab-sim.
2. RFI coherency per integration (the time-averaged Gram matrix of the field).
3. Sky coherency: the known calibrator plus faint unmodelled sources (E4).
4. Gains from theta (shared parameterisation with the compression model).
5. Noise: thermal, optionally heavy-tailed (E8).
6. Receiver compression on signal and noise (E6), from each antenna's total power.

The parameters theta enter only through ``gain_z``. Everything else -- RFI
sources and powers, trajectory errors, faint sky, saturation powers, the
Student-t degrees of freedom, the noise -- is latent and drawn afresh in every
call: those are the latent variables z that simulation-based inference
marginalises over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import jax
import jax.numpy as jnp

from tabsim_sbi import forward as fw
from tabsim_sbi.enhancements import emitters as e1
from tabsim_sbi.enhancements import heavy_tail as e8
from tabsim_sbi.enhancements import receiver as e6
from tabsim_sbi.enhancements.sky import FaintSkyConfig, sample_faint_sky
from tabsim_sbi.gains import GainParameterisation
from tabsim_sbi.geometry import ObservationGeometry


@dataclass(frozen=True)
class SimConfig:
    """Switches and priors for each enhancement. Defaults = tab-sim (V0).

    Every range is a prior, drawn afresh in every simulation. Values marked
    "to be set" in the docs should eventually come from real data.
    """

    # Modelled satellites: intrinsic power = nominal * 10^(Pv_log10_sigma * N(0,1)).
    # 0 means the simulator knows the power exactly; real data never do.
    Pv_log10_sigma: float = 0.0
    # --- E1: RFI the inference model does not describe -----------------------
    # (a) TLE position errors of the modelled satellites, m and m/s in radial / along-track / cross-track
    tle_sigma_rtn: Optional[Tuple[float, float, float]] = None
    tle_drift_rtn: Optional[Tuple[float, float, float]] = None
    # (b) catalogue satellites left out of the model (the geometry's pool)
    unmodelled_prob: float = 0.0
    unmodelled_log10_Pv: Optional[Tuple[float, float]] = None  # None: their nominal power
    # (c) unknown satellites on random circular orbits: arbitrary RFI
    n_random_sat: int = 0  # slots; each is on with probability random_sat_prob
    random_sat_prob: float = 0.5
    random_sat_offset_deg: Tuple[float, float] = (1.0, 20.0)  # from the pointing at mid-scan
    random_sat_alt_km: Tuple[float, float] = (1000.0, 36000.0)
    random_sat_log10_S_iso: Tuple[float, float] = (3.5, 5.5)  # isotropic flux density at the array, Jy
    # (d) stationary ground transmitters around the array
    n_ground: int = 0
    ground_prob: float = 1.0
    ground_log10_Pv: Tuple[float, float] = (-11.0, -9.0)
    ground_range_km: Tuple[float, float] = (10.0, 80.0)
    # --- E4: unmodelled faint sky ----------------------------------------------
    faint_sky: Optional[FaintSkyConfig] = None
    # --- E6: receiver compression; saturation power in Jy, fixed or log-uniform per antenna
    P_sat: Optional[float] = None
    P_sat_log10: Optional[Tuple[float, float]] = None
    # --- E8: heavy-tailed noise; fixed nu, or a log10 range to draw it from per simulation
    student_nu: Optional[float] = None
    student_log10_nu: Optional[Tuple[float, float]] = None
    # thermal noise: "thermal" (tab-sim) or "none"
    noise: str = "thermal"


@dataclass(frozen=True)
class Simulator:
    geom: ObservationGeometry
    gains: GainParameterisation
    config: SimConfig = field(default_factory=SimConfig)

    @property
    def has_rfi(self) -> bool:
        g, c = self.geom, self.config
        return bool(g.n_sat or (g.n_pool and c.unmodelled_prob > 0) or c.n_random_sat or c.n_ground)

    # ------------------------------------------------------------------
    def rfi_sources(self, key):
        """True trajectories (n_src, n_tf, 3) and intrinsic powers (n_src, n_freq) of every emitter."""
        g, c = self.geom, self.config
        k_tle, k_pv, k_pool, k_rand, k_gpos, k_gpv = jax.random.split(key, 6)
        tf = g.times_fine
        xyz, Pvs = [], []

        if g.n_sat:
            sat_xyz = g.sat_xyz
            if c.tle_sigma_rtn is not None:
                offsets = e1.sample_tle_offsets(k_tle, g.n_sat, tf, c.tle_sigma_rtn, c.tle_drift_rtn)
                sat_xyz = e1.perturb_trajectories(sat_xyz, offsets, g.dt_fine)
            xyz.append(sat_xyz)
            Pvs.append(g.sat_Pv * 10.0 ** (c.Pv_log10_sigma * jax.random.normal(k_pv, (g.n_sat, 1))))

        if g.n_pool and c.unmodelled_prob > 0:
            xyz.append(g.pool_xyz)
            Pvs.append(e1.sample_unmodelled(k_pool, g.n_pool, g.n_freq, c.unmodelled_prob, g.pool_Pv, c.unmodelled_log10_Pv))

        if c.n_random_sat:
            rx, rpv = e1.sample_random_satellites(
                k_rand, c.n_random_sat, tf, g.ants_xyz, g.pointing, g.n_freq, c.random_sat_prob,
                c.random_sat_offset_deg, c.random_sat_alt_km, c.random_sat_log10_S_iso)
            xyz.append(rx)
            Pvs.append(rpv)

        if c.n_ground:
            itrf = e1.sample_ground_emitters(k_gpos, c.n_ground, g.ants_itrf, c.ground_range_km)
            xyz.append(e1.ground_to_inertial(itrf, g.rot))
            k_on, k_p = jax.random.split(k_gpv)
            on = jax.random.bernoulli(k_on, c.ground_prob, (c.n_ground, 1))
            Pvs.append(jnp.broadcast_to(e1.sample_log_uniform(k_p, (c.n_ground, 1), c.ground_log10_Pv) * on, (c.n_ground, g.n_freq)))

        return jnp.concatenate(xyz, axis=0), jnp.concatenate(Pvs, axis=0)

    def rfi_field(self, xyz, Pv):
        """Per-antenna RFI field (n_src, n_tf, n_ant, n_freq): amplitude times fringe phasor."""
        g = self.geom
        u, d = fw.source_vectors(xyz, g.ants_xyz)
        beam = fw.airy_voltage(fw.angle_to(u, g.pointing), g.freqs, g.dish_d)
        Pv_t = jnp.broadcast_to(Pv[:, None, :], (Pv.shape[0], g.n_time_fine, g.n_freq))
        return fw.rfi_amplitude(Pv_t, d, beam) * fw.fringe_phasor(d + g.ants_w[None], g.freqs)

    def sky(self, key):
        """Sky coherency (n_time, n_freq, n_ant, n_ant): known sky plus E4."""
        g = self.geom
        I, lmn = g.ast_I, g.ast_lmn
        sigma = jnp.zeros(lmn.shape[0])
        cfg = self.config.faint_sky
        if cfg is not None:
            If, lmnf, sf = sample_faint_sky(key, cfg, g.n_freq)
            I, lmn, sigma = jnp.concatenate([I, If]), jnp.concatenate([lmn, lmnf]), jnp.concatenate([sigma, sf])
        I_app = fw.apparent_flux(I, lmn, g.freqs, g.dish_d)
        ext = cfg is not None and cfg.extended_frac > 0
        return fw.sky_coherency(I_app, lmn, g.ants_uvw, g.freqs, sigma if ext else None)

    # ------------------------------------------------------------------
    def simulate(self, key, gain_z):
        """One simulation. Returns ``(vis_obs (n_time, n_bl, n_freq), aux)``."""
        g, c = self.geom, self.config
        k_rfi, k_sky, k_noise, k_nu, k_t, k_sat = jax.random.split(key, 6)

        if self.has_rfi:
            xyz, Pv = self.rfi_sources(k_rfi)
            R_rfi = fw.rfi_coherency(self.rfi_field(xyz, Pv), g.n_int)[:, 0]
        else:
            R_rfi = jnp.zeros((g.n_time, g.n_freq, g.n_ant, g.n_ant), dtype=jnp.complex128)
        R_sky = self.sky(k_sky)

        gains = self.gains.gains(gain_z, g.n_freq)
        R_sig = fw.apply_gains(R_sky + R_rfi, gains)
        signal = fw.to_baselines(R_sig, g.a1, g.a2)

        shape = (g.n_time, g.n_bl, g.n_freq)
        if c.noise == "none":
            noise = jnp.zeros(shape, dtype=jnp.complex128)
        elif c.noise == "thermal":
            noise = fw.thermal_noise(k_noise, shape, g.noise_std[None, None, :])
        else:
            raise ValueError(f"unknown noise model {c.noise!r}")
        if c.student_nu is not None or c.student_log10_nu is not None:
            nu = c.student_nu if c.student_nu is not None else e8.sample_nu(k_nu, c.student_log10_nu)
            noise = noise * e8.student_t_scale(k_t, shape[:2], nu)[..., None]
        vis = signal + noise

        P = fw.autos(R_sig) + g.SEFD[None, :, None]  # (t, f, p) total power per antenna, Jy
        if c.P_sat is not None or c.P_sat_log10 is not None:
            P_sat = (jnp.full((g.n_ant,), c.P_sat) if c.P_sat is not None
                     else e1.sample_log_uniform(k_sat, (g.n_ant,), c.P_sat_log10))
            vis = e6.apply_compression(vis, e6.compression_factor(P, P_sat, g.SEFD[None, :, None]), g.a1, g.a2)

        aux = {
            "vis_rfi": fw.to_baselines(R_rfi, g.a1, g.a2),
            "vis_ast": fw.to_baselines(R_sky, g.a1, g.a2),
            "gains": gains,
            "noise": noise,
            "total_power": P,
        }
        return vis, aux
