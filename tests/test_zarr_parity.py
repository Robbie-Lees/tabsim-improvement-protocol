"""Rebuild the geometry of a real tab-sim run and reproduce its stored vis_rfi.

Uses the pipeline's run (runs/sbi_cal, made by ``python pipeline/run_tabsim.py``) when it
exists, or any tab-sim ``.zarr`` output with TLE satellites named by the environment
variable TABSIM_SBI_TEST_ZARR; skipped when there is neither. On the pipeline's run this
agrees to ~1e-8 relative.
"""

import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RUNS = sorted(glob.glob(os.path.join(_REPO, "runs", "sbi_cal", "*", "*.zarr")))
PATH = os.environ.get("TABSIM_SBI_TEST_ZARR") or (_RUNS[0] if _RUNS else None)
pytestmark = pytest.mark.skipif(not PATH, reason="no tab-sim run: run pipeline/run_tabsim.py or set TABSIM_SBI_TEST_ZARR")


def test_vis_rfi_reproduced_from_zarr_geometry():
    xr = pytest.importorskip("xarray")
    from tabsim_sbi import GainParameterisation, SimConfig, Simulator, from_tabsim_zarr

    i0, i1 = 10, 14
    g = from_tabsim_zarr(PATH, time_range=(i0, i1))
    gp = GainParameterisation(g.times, g.n_ant, n_g=1)
    _, aux = Simulator(g, gp, SimConfig(noise="none")).simulate(jax.random.PRNGKey(0), jnp.zeros(gp.n_params))
    ref = xr.open_zarr(PATH).vis_rfi.isel(time=slice(i0, i1)).values
    np.testing.assert_allclose(aux["vis_rfi"], ref, rtol=1e-6, atol=1e-6 * np.abs(ref).max())
    np.testing.assert_allclose(np.einsum("tij,pj->tpi", g.rot, g.ants_itrf), g.ants_xyz, atol=1e-3)
