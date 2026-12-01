"""Simulator enhancements for calibrator scans: the first four non-Gaussian effects added to tab-sim.

Each module is a set of pure JAX functions that draw one effect's latent
variables and apply it; :mod:`tabsim_sbi.simulator` composes them.

E1 :mod:`.emitters`    RFI the model does not describe: TLE errors, catalogue
                       satellites left out, unknown satellites on random orbits,
                       ground transmitters
E4 :mod:`.sky`         unmodelled faint sky around the calibrator
E6 :mod:`.receiver`    receiver compression at high total power
E8 :mod:`.heavy_tail`  heavy-tailed (Student-t) noise
"""
