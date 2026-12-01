"""Shared setup for the pipeline: the tab-sim 0.1.0 observation, the gain prior and the scenarios."""

from __future__ import annotations

import glob
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")
FIGURES = os.path.join(REPO, "docs", "figures")

try:  # installed (pip install -e .) or not: the scripts run from a fresh clone either way
    import tabsim_sbi  # noqa: F401  (x64)
except ImportError:
    sys.path.insert(0, os.path.join(REPO, "src"))

from tabsim_sbi import GainParameterisation, SimConfig, from_tabsim_zarr  # noqa: E402
from tabsim_sbi.enhancements.sky import FaintSkyConfig  # noqa: E402


def add_device_arg(parser):
    """``--cpu``: run JAX on the CPU even when a GPU is available (the default uses the GPU if JAX sees one)."""
    parser.add_argument("--cpu", action="store_true", help="run on the CPU even if JAX can see a GPU")


def use_device(args):
    """Apply ``--cpu``; call right after parsing, before any JAX computation."""
    import jax

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # share an 8 GB GPU without grabbing 75% of it
    if args.cpu:
        jax.config.update("jax_platforms", "cpu")

N_MODELLED = 2        # the brightest satellites are in the model; the rest are left out (E1)
N_INT_MODEL = 3       # fine samples per 2 s in the compression model (fringes <= 0.32 Hz here)
RFI_LENGTH_SCALE = 24.0  # s, Paper II


def zarr_path():
    hits = sorted(glob.glob(os.path.join(REPO, "runs", "sbi_cal", "*", "*.zarr")))
    if not hits:
        raise FileNotFoundError("No tab-sim run under runs/sbi_cal: run python pipeline/run_tabsim.py first.")
    return hits[0]


def satellite_order(path):
    """Satellites sorted by peak apparent amplitude, brightest first."""
    import xarray as xr

    A = np.abs(xr.open_zarr(path).rfi_tle_sat_A.values)  # (s, t, a, f)
    return np.argsort(-A.reshape(A.shape[0], -1).max(axis=1))


def load_geometry(path=None, all_known=False):
    """Geometry of the tab-sim scan. The model knows the calibrator and the brightest satellites.

    ``all_known=True`` keeps every source and satellite (used to reconstruct the
    total power of the tab-sim scene for E6).
    """
    path = path or zarr_path()
    if all_known:
        return from_tabsim_zarr(path)
    order = satellite_order(path)
    return from_tabsim_zarr(path, modelled=np.sort(order[:N_MODELLED]), known_sources=[0])


def gain_param(geom):
    """Gains: log-amplitude (sd 0.1) and phase (sd 0.3 rad) on 2 inducing points per antenna."""
    return GainParameterisation(geom.times, geom.n_ant, n_g=2, length_scale=120.0, sigma_amp=0.1, sigma_phase=0.3)


# Priors for each effect. Every range is drawn afresh in every simulation.
E1 = dict(Pv_log10_sigma=0.2,                                   # modelled satellites' power known to +-0.2 dex
          tle_sigma_rtn=(40.0, 180.0, 50.0), tle_drift_rtn=(0.05, 0.5, 0.05),  # day-old TLEs
          unmodelled_prob=0.5, unmodelled_log10_Pv=(-6.0, -4.0),            # catalogue satellites left out
          n_random_sat=2, random_sat_prob=0.5, random_sat_offset_deg=(2.0, 30.0),
          random_sat_alt_km=(1000.0, 36000.0), random_sat_log10_S_iso=(3.5, 5.5),  # unknown satellites
          n_ground=1, ground_prob=0.5, ground_log10_Pv=(-11.0, -9.0))       # a ground transmitter
E4 = dict(faint_sky=FaintSkyConfig(rate=15.0, n_max=32, S_min=0.05, S_max=1.0, alpha=1.6, r_max_deg=1.0))
E6 = dict(P_sat_log10=(2.8, 3.5))    # saturation 630-3200 Jy per antenna
E8 = dict(student_log10_nu=(0.5, 1.3))  # Student-t, nu 3-20

SCENARIOS = {
    "baseline": SimConfig(),
    "E1": SimConfig(**E1),
    "E4": SimConfig(**E4),
    "E6": SimConfig(**E6),
    "E8": SimConfig(**E8),
    "all": SimConfig(**E1, **E4, **E6, **E8),
}
