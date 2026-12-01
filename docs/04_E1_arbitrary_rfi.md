# E1: arbitrary RFI

## What it is for

Calibration with TABASCAL (Paper II) models the RFI from a list of known satellites on their
catalogue (TLE) orbits. Real data contain more than that list: satellites the list leaves out,
satellites no catalogue lists at all, ground transmitters, and errors in the orbits of the
satellites that are listed. E1 puts all of these into the simulator as latent variables, drawn
afresh in every simulation, so that the SBI posterior on the gains is marginalised over them. The
compression model keeps only the known satellites on their TLE orbits (variant A1), so with E1 on
it is **wrong by construction**: this is the case the protocols exist for.

## The four kinds of arbitrary RFI

| Kind | Model | `SimConfig` switches | Pipeline prior (`pipeline/common.py`) |
|---|---|---|---|
| Modelled satellites, uncertain | power scaled by `10^(σ·N(0,1))`; trajectory offset `δ(t) = δ₀ + δ̇ (t − t_mid)` in each satellite's radial / along-track / cross-track frame | `Pv_log10_sigma`, `tle_sigma_rtn`, `tle_drift_rtn` | ±0.2 dex; σ = (40, 180, 50) m (3-D rms 191 m, Paper II's day-old TLEs), drift (0.05, 0.5, 0.05) m/s |
| Catalogue satellites left out of the model | tab-sim's own TLE trajectories for the satellites the model does not know (`geom.pool`); each on with probability `p`, power log-uniform | `unmodelled_prob`, `unmodelled_log10_Pv` | p = 0.5, `Pv` 10⁻⁶–10⁻⁴ W/Hz |
| Unknown satellites | random circular orbits (below) | `n_random_sat`, `random_sat_prob`, `random_sat_offset_deg`, `random_sat_alt_km`, `random_sat_log10_S_iso` | 2 slots, each on with p = 0.5; offset 2–30°; altitude 1,000–36,000 km; `S_iso` 10^3.5–10^5.5 Jy |
| Ground transmitters | random range (uniform in area), azimuth and mast height, co-rotating with the array | `n_ground`, `ground_prob`, `ground_log10_Pv`, `ground_range_km` | 1 slot, p = 0.5, `Pv` 10⁻¹¹–10⁻⁹ W/Hz, 10–80 km |

Every source, once placed, goes through the same physics as tab-sim's: the Airy voltage beam
of each antenna towards the source, the near-field fringe phase `exp(−2πi ν |x_s − x_p| / c)`,
and the time average of the field's Gram matrix over each integration
(`forward.rfi_coherency`). With all switches off, the simulator reproduces tab-sim 0.1.0's
`vis_rfi` to 1e-8 ([02](02_forward_model.md)).

## Unknown satellites on random orbits

An unknown satellite is described by where it is at mid-scan and where it is going:

* its offset from the pointing, uniform in **solid angle** between the limits
  (`cos θ` uniform), and its position angle, uniform;
* its altitude, uniform, which fixes the orbital radius `r` and the mean motion `n = sqrt(GM/r³)`;
* its heading across the sky, uniform.

`geometry.circular_orbit` turns that into a great circle of radius `r` through the mid-scan
position, `x(t) = r (cos n(t − t_mid) p̂₀ + sin n(t − t_mid) v̂)`, in the same inertial frame
tab-sim uses for its satellites. It is pure JAX, so the simulator vmaps it over the slots inside
each simulation.

The brightness prior is on the **isotropic flux density** the satellite delivers to the array,
`S_iso = Pv / (4π d²)` (log-uniform), not on its transmitted power `Pv`. A transmitter at
1,000 km and one at 36,000 km then span the same range of interference before the beam, which
is what matters for calibration. The simulator converts back with `Pv = S_iso · 4π d_mid² · 10⁻²⁶`.
The beam then decides what reaches the visibilities: the Airy sidelobe envelope falls as θ⁻³,
so the same satellite is roughly 100× fainter at 20° than at 4° from the pointing.

## tab-sim cross-check

The showcase scan ([10](10_results.md)) uses tab-sim 0.1.0's own `satellite` source (circular
orbits from a `.ole` file and `tabsim.jax.coordinates.orbit`) and `stationary` source (a `.loc`
file) for an unknown satellite and a ground transmitter, so E1's arbitrary RFI is also tested on
emitters simulated by tab-sim rather than by this package. The tab-sim satellite's power
(3×10⁻⁷ W/Hz at 10,000 km) is `S_iso ≈ 2×10⁴ Jy`, inside the prior above.

tab-sim 0.1.0 cannot yet write a run that holds both TLE and circular-orbit satellites: the zarr
writer gives both arrays the dimension `sat_src` and fails with "conflicting sizes". The pipeline
therefore runs the unknown emitters as a second tab-sim run of the same observation and adds the
visibilities, which is exact because visibilities are linear in the sources. This is worth
reporting upstream.

## How it serves SBI

Score compression under a wrong model loses optimality but not validity, as long as the same
compression is applied to the data and to every simulation (Alsing & Wandelt 2018). E1 tests
exactly that. A position error δ changes the fringe phase on a baseline *b* by about
`2π (b/λ)(δ_⊥/d)`, a per-antenna phase that the model's per-antenna RFI amplitude `A_ps` absorbs
while it varies slowly; an unknown satellite has no `A_ps` at all, so its whole signal ends up in
the gains or in the residual.

## Verified (`tests/test_emitters.py`)

RTN basis orthonormal with the along-track axis on the velocity; an along-track offset moves the
satellite by exactly that distance; TLE-offset prior scales; ground emitters at the requested
range that co-rotate with the array; left-out satellites switch on with the right probability;
unknown satellites at the requested offset, altitude and `S_iso`, at constant radius, and off when
their probability is 0; the simulator with all E1 options is finite and jit-able and leaves the sky untouched.

## To be set

* Populations and powers for the L2 band (GPS, GLONASS, Galileo, BeiDou) and for ground
  transmitters near the site: realistic priors need real MeerKAT data (V3).
* Drift rates, and whether along-track error should grow quadratically with TLE age (drag).
