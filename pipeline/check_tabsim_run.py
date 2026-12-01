"""Step 2 of the pipeline: check the tab-sim 0.1.0 run and the geometry read from it.

    python pipeline/check_tabsim_run.py [--cpu]

* lists the satellites, their angular separations and peak RFI amplitudes;
* rebuilds tab-sim's stored RFI and sky visibilities from the cached geometry with this
  package's forward model (the Gaussian limit of the simulator) and reports the
  relative error -- the V0 parity check on a tab-sim 0.1.0 run.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from common import N_MODELLED, add_device_arg, load_geometry, satellite_order, use_device, zarr_path  # noqa: E402
from tabsim_sbi import SimConfig, Simulator  # noqa: E402
from tabsim_sbi.gains import GainParameterisation  # noqa: E402

p = argparse.ArgumentParser()
add_device_arg(p)
use_device(p.parse_args())

path = zarr_path()
ds = xr.open_zarr(path)
print("store:", os.path.basename(path))
print("tab-sim attrs:", {k: ds.attrs[k] for k in ("n_time", "n_int_samples", "n_ant", "int_time", "chan_width") if k in ds.attrs})
print("variables:", sorted(ds.data_vars)[:40])
sep = ds.rfi_tle_sat_ang_sep.values  # (s, t, a) deg
A = np.abs(ds.rfi_tle_sat_A.values)
order = satellite_order(path)
for s in range(sep.shape[0]):
    print(f"  satellite {s} ({ds.rfi_tle_sat_orbit.values[s][:24] if 'rfi_tle_sat_orbit' in ds else ''}): "
          f"separation {sep[s].min():5.1f}-{sep[s].max():5.1f} deg, peak |A|^2 {A[s].max()**2:6.2f} Jy, "
          f"{'modelled' if s in order[:N_MODELLED] else 'LEFT OUT (E1)'}")
print("point sources:", int(ds.attrs.get("n_ast_p_src", 0)), "| fluxes (Jy):", np.round(ds.ast_p_I.values.mean(1).ravel(), 2))

# V0 parity: every satellite and source known, unit gains, no noise -> tab-sim's vis_rfi and vis_ast.
g = load_geometry(path, all_known=True)
gp = GainParameterisation(g.times, g.n_ant, n_g=1)
_, aux = jax.jit(Simulator(g, gp, SimConfig(noise="none")).simulate)(jax.random.PRNGKey(0), jnp.zeros(gp.n_params))
for name in ("vis_rfi", "vis_ast"):
    ref = ds[name].values
    err = float(np.max(np.abs(np.asarray(aux[name]) - ref)) / np.max(np.abs(ref)))
    print(f"parity {name}: max |ours - tab-sim| / max |tab-sim| = {err:.2e}")
noise = ds.noise_data.values
print(f"tab-sim noise std per component: {noise.real.std():.4f} Jy (geometry says {float(g.noise_std[0]):.4f})")
print(f"|vis_rfi| mean {np.abs(ds.vis_rfi.values).mean():.2f} Jy, max {np.abs(ds.vis_rfi.values).max():.2f} Jy")
