"""Step 1 of the pipeline: run tab-sim 0.1.0 for the calibrator scan.

    python pipeline/run_tabsim.py [--orbit-cache FILE] [--stage-dir DIR] [--out DIR]

Two runs, about a minute each on a laptop CPU:

  runs/sbi_cal       the calibrator scan: a 10 Jy calibrator, 15 faint field sources, 4 GPS satellites
  runs/sbi_showcase  the same scan with only an unknown satellite and a ground transmitter (arbitrary
                     RFI); a separate run because tab-sim 0.1.0 cannot write TLE and circular-orbit
                     satellites into one store

Works from any terminal: tab-sim's ``sim-vis`` command is called through the Python that runs this
script, so it uses whichever environment has tab-sim installed. Each run is staged in a scratch
directory (default: the system's temporary directory) and copied to --out once tab-sim's own
completion marker ("Total simulation time" in its log) is there, because sim-vis can exit with an
error code after a complete run. On WSL, keep --stage-dir off the Windows drives (/mnt/...): writing
the zarr store there can fail under memory pressure.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SIM_VIS = "import sys; from tabsim.scripts.sim_vis import cli; sys.argv[0] = 'sim-vis'; sys.exit(cli())"
SUMMARY = ("Found", "NORAD IDs", "Adding", "Maximum RFI Amp", "Maximum Fringe", "Recommended n_int",
           "Total simulation time")

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--orbit-cache", default=None,
               help="GPS orbit table for 2020-10-12 (tab-sim 0.0.9 cache format); default: the one in the installed tabsim")
p.add_argument("--stage-dir", default=os.path.join(tempfile.gettempdir(), "tabsim_sbi_staging"),
               help="scratch directory for the runs (default: %(default)s)")
p.add_argument("--out", default=os.path.join(REPO, "runs"), help="where the finished runs go (default: %(default)s)")
args = p.parse_args()

# tab-sim runs on the CPU here; a few dask workers keep memory in check.
env = dict(os.environ)
env.setdefault("DASK_NUM_WORKERS", "2")
env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
env.setdefault("JAX_PLATFORMS", "cpu")


def run(name, config_cmd):
    work = os.path.join(args.stage_dir, name)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    subprocess.run(config_cmd + [work], check=True, env=env)
    log = os.path.join(work, "sim.log")
    print(f"== {name}: running tab-sim (log: {log})", flush=True)
    with open(log, "w") as f:
        subprocess.run([sys.executable, "-c", SIM_VIS, "-c", os.path.join(work, "sim_config.yaml")],
                       cwd=work, stdout=f, stderr=subprocess.STDOUT, env=env)
    with open(log, errors="replace") as f:
        lines = f.read().splitlines()
    for line in [x for x in lines if any(k in x for k in SUMMARY)][:20]:
        print("   ", line.strip())
    logs = glob.glob(os.path.join(work, "out", "*", "log_sim_*.txt"))
    done = False
    for path in logs:
        with open(path, errors="replace") as f:
            done = done or "Total simulation time" in f.read()
    if not done:
        print("\n".join(lines[-30:]))
        sys.exit(f"== {name}: tab-sim did not complete; see {log}")
    dest = os.path.join(args.out, name)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(os.path.join(work, "out"), dest)
    print(f"== {name} copied to {dest}", flush=True)


cal_cmd = [sys.executable, os.path.join(HERE, "make_tabsim_config.py")]
if args.orbit_cache:
    cal_cmd += ["--orbit-cache", os.path.abspath(args.orbit_cache)]
run("sbi_cal", cal_cmd)
run("sbi_showcase", [sys.executable, os.path.join(HERE, "make_showcase_config.py"), os.path.join(args.stage_dir, "sbi_cal")])
