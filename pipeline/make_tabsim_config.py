"""Step 1 of the pipeline: a tab-sim 0.1.0 configuration for a calibrator scan with GPS interference.

    python pipeline/make_tabsim_config.py <work_dir> [--n-ant 16] [--n-time 90] [--n-int 128]

Writes into <work_dir>:
  sim_config.yaml        tab-sim 0.1.0 configuration (run with: sim-vis -c sim_config.yaml)
  calibrator.skymodel    a 10 Jy point calibrator at the phase centre (point-source model format)
  gps_l2.rfimodel        spectral model for the GPS satellites at L2 (1227.6 MHz)
  orbits/                the cached GPS orbit table for the observation date (offline, no SatChecker)

The scan: MeerKAT's first N antennas, 1.227 GHz, one 209 kHz channel, 2 s integrations,
pointing (RA 27, Dec -30) during the 2020-10-12 pass screened for the NN training sims
(several GPS satellites within 30 deg, none closer than ~13 deg). tab-sim also draws
random faint point sources in the field: the calibration model knows only the
calibrator, so they are the unmodelled sky (E4) in the "observed" data. Gains are left
at unity in tab-sim; the pipeline applies known gains afterwards, so the truth is exact.
"""

import argparse
import json
import os
import shutil

import yaml

DATE = "2020-10-12"
START = "2020-10-12T22:13:00"
RA, DEC = 27.0, -30.0

p = argparse.ArgumentParser()
p.add_argument("work_dir")
p.add_argument("--n-ant", type=int, default=16)
p.add_argument("--n-time", type=int, default=90)
p.add_argument("--n-int", type=int, default=128)
p.add_argument("--n-faint", type=int, default=15)
p.add_argument("--gps-power", type=float, default=1e-5, help="W/Hz at L2 before power_scale")
p.add_argument("--orbit-cache", default=None,
               help=f"GPS orbit table for {DATE} (tab-sim 0.0.9's column-oriented cache, "
                    f"{DATE}-navstar.json); default: tabsim/data/rfi/tles/ in the installed tabsim")
args = p.parse_args()

import tabsim  # noqa: E402

work = os.path.abspath(args.work_dir)
os.makedirs(os.path.join(work, "orbits"), exist_ok=True)

# Cached GPS orbits for the date. tab-sim 0.0.9 wrote these caches into its package
# directory; 0.1.0 does not ship them, so pass --orbit-cache on a fresh install.
cache = args.orbit_cache or os.path.join(os.path.dirname(tabsim.__file__), "data", "rfi", "tles", f"{DATE}-navstar.json")
if not os.path.exists(cache):
    raise SystemExit(f"No GPS orbit table at {cache}. The run is offline by design: pass --orbit-cache "
                     f"with a {DATE} navstar table (tab-sim 0.0.9 cache format).")
table = json.load(open(cache))
records = [{k: table[k][i] for k in table} for i in table["NORAD_CAT_ID"]]
with open(os.path.join(work, "orbits", f"{DATE}-navstar.json"), "w") as f:
    json.dump(records, f)
norad_ids = sorted({int(r["NORAD_CAT_ID"]) for r in records})

# Check that tab-sim 0.1.0 reads the orbit directory before configuring a run on it.
from tabsim.orbit import read_extra_orbit_dir  # noqa: E402

orbits = read_extra_orbit_dir(os.path.join(work, "orbits"))
print(f"orbit table: {len(orbits)} records for {len(norad_ids)} GPS satellites")

with open(os.path.join(work, "gps_l2.rfimodel"), "w") as f:
    f.write("norad_id,sat_name,object_id,sig_type,power,freq,band_width\n")
    for r in records:
        name = str(r.get("OBJECT_NAME", "NAVSTAR")).replace(",", " ")
        f.write(f"{int(r['NORAD_CAT_ID'])},{name},{r.get('OBJECT_ID', '')},gauss,{args.gps_power},1227600000.0,20000000.0\n")

with open(os.path.join(work, "calibrator.skymodel"), "w") as f:
    f.write("src_id,I,Q,U,V,spec_idx,ref_freq,ra,dec\n")
    f.write(f"0,10.0,0.0,0.0,0.0,0.0,1227000000.0,{RA},{DEC}\n")

config = {
    "telescope": {"name": "MeerKAT", "n_ant": args.n_ant},
    "observation": {
        "target_name": "calibrator", "ra": RA, "dec": DEC,
        "start_time_jd": None, "start_time_lha": None, "start_time_isot": START,
        "int_time": 2.0, "n_time": args.n_time, "n_int": args.n_int,
        "start_freq": 1.227e9, "chan_width": 209e3, "n_freq": 1, "SEFD": 420.0,
        "auto_corrs": False, "no_w": False, "random_seed": 12345, "visibility_precision": "double",
    },
    "ast_sources": {"point": {
        "path": os.path.join(work, "calibrator.skymodel"),
        "random": {"n_src": args.n_faint, "I_pow_law": 1.6, "min_I": 0.05, "max_I": 1.0, "max_sep": 3600.0,
                   "n_beam": 5, "random_seed": 7, "si_mean": 0.7, "si_std": 0.2},
    }},
    "rfi_sources": {"tle_satellite": {
        "norad_ids": norad_ids, "extra_orbit_dir": os.path.join(work, "orbits"), "extra_orbit_max_age_days": None,
        "offline": True, "norad_spec_model": os.path.join(work, "gps_l2.rfimodel"),
        "max_ang_sep": 30, "min_alt": 10, "vis_step": 1.0, "power_scale": 1.0,
    }},
    "gains": {"G0_mean": 1.0, "G0_std": 0.0, "Gt_std_amp": 0, "Gt_std_phase": 0},
    "output": {"path": os.path.join(work, "out"), "prefix": "sbi_cal", "overwrite": True, "zarr": True, "ms": False,
               "save_rfi_amplitudes": True, "flag_data": False},
    "diagnostics": {"signal_stats": False, "rfi_seps": False, "src_alt": False, "uv_cov": False},
    "dask": {"max_chunk_MB": 100.0},
}
with open(os.path.join(work, "sim_config.yaml"), "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)
print("wrote", os.path.join(work, "sim_config.yaml"))
