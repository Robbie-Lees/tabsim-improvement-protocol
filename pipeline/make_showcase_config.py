"""Step 1b of the pipeline: arbitrary RFI for the showcase scan, simulated by tab-sim.

    python pipeline/make_showcase_config.py <main_work_dir> <showcase_work_dir>

Configures a second run of the same observation holding two emitters that no catalogue
lists and the calibration model knows nothing about, both simulated natively by
tab-sim 0.1.0:

* an unknown satellite on a circular 10,000 km orbit (tab-sim's ``satellite`` source),
  whose elements are found by searching tab-sim's own orbit function for a pass about
  4 deg from the calibrator at mid-scan, so it sweeps through the near sidelobes;
* a ground transmitter 40 km from the array (tab-sim's ``stationary`` source).

The two catalogue satellites the model leaves out and the 15 faint field sources
are already in the main run.
"""

import glob
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
import yaml

jax.config.update("jax_enable_x64", True)
from tabsim.jax.coordinates import orbit  # noqa: E402

main_dir, work = (os.path.abspath(a) for a in sys.argv[1:3])
os.makedirs(work, exist_ok=True)
cfg = yaml.safe_load(open(os.path.join(main_dir, "sim_config.yaml")))
ds = xr.open_zarr(glob.glob(os.path.join(main_dir, "out", "*", "*.zarr"))[0])

tf = np.asarray(ds.time_fine.values, dtype=np.float64)
i_mid = len(tf) // 2
centre = np.asarray(ds.ants_xyz.values)[i_mid].mean(axis=0)
ra, dec = np.deg2rad(float(ds.attrs["target_ra"])), np.deg2rad(float(ds.attrs["target_dec"]))
pointing = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])

ALT, TARGET_SEP = 10_000e3, 4.0
inc, node, peri = np.meshgrid(np.arange(1.0, 180.0, 2.0), np.arange(0.0, 360.0, 2.0), np.arange(0.0, 360.0, 1.0), indexing="ij")
inc, node, peri = inc.ravel(), node.ravel(), peri.ravel()
pos = jax.vmap(lambda i, n, p: orbit(jnp.array([tf[i_mid]]), ALT, i, n, p)[0])(inc, node, peri)
rel = np.asarray(pos) - centre
sep = np.rad2deg(np.arccos(np.clip(rel @ pointing / np.linalg.norm(rel, axis=1), -1, 1)))
best = int(np.argmin(np.abs(sep - TARGET_SEP)))
elements = dict(elevation=ALT, inclination=float(inc[best]), lon_asc_node=float(node[best]), periapsis=float(peri[best]))
track = np.asarray(orbit(jnp.asarray(tf), ALT, elements["inclination"], elements["lon_asc_node"], elements["periapsis"]))
r_t = track - np.asarray(ds.ants_xyz.values).mean(axis=1)
sep_t = np.rad2deg(np.arccos(np.clip(r_t @ pointing / np.linalg.norm(r_t, axis=1), -1, 1)))
print(f"unknown satellite: {elements}; separation {sep_t.min():.2f}-{sep_t.max():.2f} deg over the scan")

with open(os.path.join(work, "unknown.ole"), "w") as f:
    f.write("sat_id,sat_name,elevation,inclination,lon_asc_node,periapsis\n")
    f.write(f"1,unknown,{ALT},{elements['inclination']},{elements['lon_asc_node']},{elements['periapsis']}\n")
with open(os.path.join(work, "unknown.rfimodel"), "w") as f:
    f.write("sat_id,sat_name,sig_type,power,freq,band_width\n1,unknown,gauss,3e-7,1227000000.0,20000000.0\n")

# Ground transmitter 40 km north-east of the telescope, on a 50 m mast; the site comes from the run.
lat0, lon0 = float(ds.attrs["tel_latitude"]), float(ds.attrs["tel_longitude"])
height = float(ds.attrs["tel_elevation"]) + 50.0
d_lat, d_lon = 40e3 / 6.371e6 * np.cos(np.pi / 4), 40e3 / (6.371e6 * np.cos(np.deg2rad(lat0))) * np.sin(np.pi / 4)
with open(os.path.join(work, "ground.loc"), "w") as f:
    f.write("loc_id,loc_name,latitude,longitude,elevation\n")
    f.write(f"1,tower,{lat0 + np.rad2deg(d_lat):.5f},{lon0 + np.rad2deg(d_lon):.5f},{height:.1f}\n")
with open(os.path.join(work, "ground.rfimodel"), "w") as f:
    f.write("loc_id,loc_name,sig_type,power,freq,band_width\n1,tower,gauss,1.5e-9,1227000000.0,20000000.0\n")

cfg["rfi_sources"]["satellite"] = {"sat_ids": [1], "circ_path": os.path.join(work, "unknown.ole"),
                                   "spec_model": os.path.join(work, "unknown.rfimodel"), "power_scale": 1.0}
cfg["rfi_sources"]["stationary"] = {"loc_ids": [1], "geo_path": os.path.join(work, "ground.loc"),
                                    "spec_model": os.path.join(work, "ground.rfimodel"), "power_scale": 1.0}
# tab-sim 0.1.0's zarr writer gives circular-orbit and TLE satellite arrays the same
# dimension name ('sat_src'), so a run with both fails. This run therefore holds only the
# unknown emitters (no TLE satellites, no sky); the pipeline adds its visibilities to the
# main run's, which is exactly what one combined run would contain.
cfg["rfi_sources"]["tle_satellite"] = {"sat_names": [], "norad_ids": []}
cfg["ast_sources"] = {"point": {"path": None, "random": {"n_src": 0}}}
cfg["output"]["path"] = os.path.join(work, "out")
cfg["output"]["prefix"] = "sbi_unknown"
cfg["observation"]["random_seed"] = 54321
with open(os.path.join(work, "sim_config.yaml"), "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("wrote", os.path.join(work, "sim_config.yaml"))
