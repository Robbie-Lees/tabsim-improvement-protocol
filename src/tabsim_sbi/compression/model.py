"""Compression model for calibrator scans: an approximate, differentiable model of the data.

A TABASCAL (Paper II) style parameterisation in standardised coordinates (prior N(0, I)):

* gains: :class:`~tabsim_sbi.gains.GainParameterisation` (shared with the simulator);
* RFI: a complex signal ``A_ps(t)`` per *modelled* satellite and antenna, a GP with a
  squared-exponential prior (length scale ``rfi_length_scale``; Paper II uses 24 s) on
  inducing points, multiplied by the fixed near-field fringe phasor
  ``K_ps(t) = exp(-2 pi i f / c (d_ps + w_p))`` from the *TLE* trajectories. No orbit
  parameters are fitted; ``A_ps`` absorbs position errors.
* sky: the known calibrator, fixed.

Nothing else is in the model: unknown emitters, faint sky, compression and heavy tails
(E1, E4, E6, E8) are exactly what it cannot describe. That is the point. The
summaries computed from it stay valid however wrong it is, because the same
function is applied to the data and to every simulation.

``mu(phi)`` returns the model visibilities (n_time, n_bl) for one channel. Only
gradients of ``mu`` are needed, so any differentiable model, including TABASCAL's own
forward pass, can replace this class in :mod:`tabsim_sbi.compression.score` and
``.hardening``.
"""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from tabsim_sbi import forward as fw
from tabsim_sbi._jax import gp_basis, inducing_times
from tabsim_sbi.gains import GainParameterisation
from tabsim_sbi.geometry import ObservationGeometry


class CompressionModel:
    def __init__(
        self,
        geom: ObservationGeometry,
        gains: GainParameterisation,
        *,
        rfi_length_scale: float = 24.0,
        rfi_spacing: Optional[float] = None,
        rfi_prior_scale: Optional[np.ndarray] = None,
        n_int_model: Optional[int] = None,
        sigma_c=None,
    ):
        if geom.n_freq != 1:
            raise ValueError("The compression model uses one channel, as the calibration protocol does.")
        self.geom, self.gp = geom, gains
        g = geom
        f = g.freqs

        # Fine samples kept by the model: n_int_model evenly spaced per integration.
        n_int_model = n_int_model or g.n_int
        if g.n_int % n_int_model:
            raise ValueError("n_int_model must divide the geometry's n_int")
        stride = g.n_int // n_int_model
        fine_idx = (np.arange(g.n_time)[:, None] * g.n_int + np.arange(stride // 2, g.n_int, stride)[None, :]).ravel()
        self.n_int_model = n_int_model
        t_fine = g.times_fine[fine_idx]

        # Fixed fringe phasors from the TLE trajectories: (n_sat, n_tf_model, n_ant)
        if g.n_sat:
            u, d = fw.source_vectors(g.sat_xyz[:, fine_idx], g.ants_xyz[fine_idx])
            self.K = fw.fringe_phasor(d + g.ants_w[fine_idx][None], f)[..., 0]
            if rfi_prior_scale is None:
                beam = fw.airy_voltage(fw.angle_to(u, g.pointing), f, g.dish_d)
                amp = jnp.abs(fw.rfi_amplitude(jnp.broadcast_to(g.sat_Pv[:, None, :], d.shape[:2] + (1,)), d, beam))
                rfi_prior_scale = jnp.sqrt(jnp.mean(amp[..., 0] ** 2, axis=(1, 2)))
            self.rfi_scale = jnp.asarray(rfi_prior_scale, dtype=jnp.float64).reshape(g.n_sat)
        else:
            self.K = jnp.zeros((0, t_fine.shape[0], g.n_ant), dtype=jnp.complex128)
            self.rfi_scale = jnp.zeros(0)
        t_rfi = inducing_times(float(g.times[0] - g.int_time / 2), float(g.times[-1] + g.int_time / 2),
                               spacing=rfi_spacing or rfi_length_scale)
        self.P_rfi = gp_basis(t_fine, t_rfi, rfi_length_scale)  # (n_tf_model, n_r)
        self.n_r = self.P_rfi.shape[1]

        # Known sky (the calibrator)
        I_app = fw.apparent_flux(g.ast_I, g.ast_lmn, f, g.dish_d)
        self.R_known = fw.sky_coherency(I_app, g.ast_lmn, g.ants_uvw, f)[:, 0]  # (t, p, q)

        # Parameter layout
        n_gain = gains.n_params
        n_rfi = 2 * g.n_sat * g.n_ant * self.n_r
        self.index = {"gain": np.arange(n_gain), "rfi": n_gain + np.arange(n_rfi)}
        self.dim = n_gain + n_rfi
        self.sigma_c = geom.noise_std[0] if sigma_c is None else sigma_c

    # ------------------------------------------------------------------
    def unpack(self, phi):
        return phi[self.index["gain"]], phi[self.index["rfi"]]

    def rfi_signal(self, z_rfi):
        """Complex A (n_sat, n_tf_model, n_ant) from standardised parameters."""
        g = self.geom
        z = z_rfi.reshape(2, g.n_sat, g.n_ant, self.n_r)
        zc = z[0] + 1j * z[1]
        return self.rfi_scale[:, None, None] * jnp.einsum("tr,spr->stp", self.P_rfi, zc) / jnp.sqrt(2.0)

    def rfi_coherency(self, z_rfi):
        g = self.geom
        if not g.n_sat:
            return jnp.zeros((g.n_time, g.n_ant, g.n_ant), dtype=jnp.complex128)
        B = (self.rfi_signal(z_rfi) * self.K)[..., None]  # (s, tf, p, 1)
        return fw.rfi_coherency(B, self.n_int_model)[:, 0, 0]  # (t, p, q)

    def gains(self, z_gain):
        return self.gp.gains(z_gain, 1)[..., 0]  # (t, p)

    def coherency(self, phi):
        z_gain, z_rfi = self.unpack(phi)
        R = self.R_known + self.rfi_coherency(z_rfi)
        gg = self.gains(z_gain)
        return gg[:, :, None] * R * jnp.conj(gg[:, None, :])

    def mu(self, phi):
        """Model visibilities (n_time, n_bl)."""
        R = self.coherency(phi)
        return R[:, self.geom.a1, self.geom.a2]

    def mu_parts(self, phi):
        """Model visibilities split into calibrator and RFI parts, both with gains applied."""
        z_gain, z_rfi = self.unpack(phi)
        gg = self.gains(z_gain)
        apply = lambda R: (gg[:, :, None] * R * jnp.conj(gg[:, None, :]))[:, self.geom.a1, self.geom.a2]
        return apply(self.R_known), apply(self.rfi_coherency(z_rfi))

    # ------------------------------------------------------------------
    def theta_blocks(self, amplitudes=True, phases=True):
        """Per-antenna gain blocks (indices into phi)."""
        return self.gp.antenna_blocks(0, amplitudes, phases)

    def init_params(self, key, rfi_init_scale=0.3):
        """A starting point for the MAP fit.

        The RFI term is bilinear in A, so A = 0 is a saddle point of the loss;
        start the RFI parameters at small random values instead.
        """
        phi = jnp.zeros(self.dim)
        n = self.index["rfi"].size
        if n:
            phi = phi.at[self.index["rfi"]].set(rfi_init_scale * jax.random.normal(key, (n,)))
        return phi
