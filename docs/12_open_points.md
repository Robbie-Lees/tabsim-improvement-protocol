# Open points

## For tab-sim (the additions we would like to make)

1. **E1 as configuration.** tab-sim 0.1.0 can already simulate unknown satellites (`satellite`,
   circular orbits) and ground transmitters (`stationary`), but only at fixed, user-given
   elements and powers. What SBI needs is *random* emitters: priors on offset, altitude, heading,
   power and on/off, drawn per simulation, plus TLE-error perturbations of the listed satellites.
   `enhancements/emitters.py` and `geometry.circular_orbit` are the reference implementation.
2. **Writer bug.** A run with both `tle_satellite` and `satellite` sources fails in the zarr writer
   ("conflicting sizes for dimension 'sat_src'"): both satellite arrays are written with the
   dimension name `sat_src`. The pipeline works around it with a second run; upstream it is a
   one-line rename (e.g. `tle_sat_src` for every TLE array, as `rfi_tle_sat_A` already uses).
3. **E4** is close to what tab-sim's random point sources already do; what is missing is a
   power-law flux distribution and a Poisson count, so the faint sky can be a latent variable.
4. **E6 and E8** are a few lines each after `calculate_vis`: compression needs each antenna's
   total power (tab-sim has the autocorrelations), Student-t noise needs one more random draw.
5. **Latitude bug.** `tabsim.jax.coordinates.itrf_to_geo` gives −36.2° for MeerKAT, whose latitude
   is −30.7°: it takes `arcsin(z / √(x² + y²))` where the geocentric latitude is
   `arctan2(z, √(x² + y²))`. The pipeline reads the site from the run's `tel_latitude` and
   `tel_longitude` attributes instead.

## For the inference

1. **Simulator priors from real data (V3).** Every E1, E6 and E8 prior here is a guess. The
   posterior is only as calibrated as the priors are right: a real emitter outside the prior (a
   brighter satellite, a closer pass, a stronger transmitter) is the next misspecification.
2. **V2 under E8.** The Student-t score (`run_protocol(nu=...)`) should lose less information than
   the Gaussian score when the noise is heavy-tailed. Not measured yet.
3. **Fiducial far from truth.** The first round uses the prior because the χ² gate does not catch
   every biased fit (E6 passes it). The second round recovers the efficiency, but a fiducial biased
   by strong unknown RFI still gives a less informative compression. Iterating the fit (re-freeze
   at the round-1 posterior mean, re-compress data and simulations) would help.
4. **Network quality.** Per-antenna MDNs on 1,000 simulations per round are the weakest link: the
   prior correction needs each mixture component narrower than its proposal, and
   `BlockPosterior.n_clipped` counts the components where it was not (they are dropped). Whitening
   by the proposal fixed most of this. On held-out simulations the networks are still somewhat
   overconfident (V1); ensembles or more simulations per round are the next steps.
5. **Block-wise NPE.** Each antenna's network sees only its own hardened summary; cross-antenna
   terms come from the Laplace correlation. Untested against a joint NPE.
6. **RFI correlation time.** The model uses Paper II's 24 s for the RFI amplitudes. At high SNR a
   shorter time may fit better; it should be chosen per observation or fitted.
7. **Scale.** The pipeline's scan is 16 antennas × 3 min with 129 fine samples per 2 s. A
   64-antenna, 15-minute scan needs the RFI Gram product chunked over time (the field is ~1 GB per
   satellite) and the hardening solves preconditioned.
8. **Variant A2** (orbit parameters inferred) is not implemented. `geometry.circular_orbit` is
   already differentiable, so unknown-satellite orbits could enter the calibration model as
   parameters.
