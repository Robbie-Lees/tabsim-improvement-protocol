"""Non-Gaussian tab-sim simulations and score-compressed SBI for calibration with arbitrary RFI.

Built on tab-sim 0.1.0 (https://github.com/chrisfinlay/tab-sim), which it imports
but never modifies. The simulator adds four effects to tab-sim's Gaussian model --
E1 RFI the model does not describe, E4 unmodelled faint sky, E6 receiver
compression, E8 heavy-tailed noise -- and Protocol A turns a MAP fit of a
calibrator scan into calibrated gain posteriors. See ``docs/00_overview.md``.
"""

from tabsim_sbi import _jax  # noqa: F401  (enables JAX x64 before anything else)
from tabsim_sbi.gains import GainParameterisation
from tabsim_sbi.geometry import ObservationGeometry, from_tabsim_zarr, synthetic_geometry
from tabsim_sbi.simulator import SimConfig, Simulator

__version__ = "0.1.0"

__all__ = [
    "GainParameterisation",
    "ObservationGeometry",
    "SimConfig",
    "Simulator",
    "from_tabsim_zarr",
    "synthetic_geometry",
]
