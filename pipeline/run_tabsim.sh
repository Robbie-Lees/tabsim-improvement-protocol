#!/bin/bash
# Step 1 of the pipeline: run tab-sim 0.1.0 for the calibrator scan (WSL, tab-sim env).
#
#   bash pipeline/run_tabsim.sh [repo_dir]        (ORBIT_CACHE=<2020-10-12-navstar.json> on a fresh tab-sim 0.1.0)
#
# Two runs, ~30 s each:
#   runs/sbi_cal       the calibrator scan: 10 Jy calibrator, 15 faint field sources, 4 GPS satellites
#   runs/sbi_showcase  the same scan with only an unknown satellite and a ground transmitter (arbitrary RFI);
#                      run separately because tab-sim 0.1.0 cannot write TLE and circular-orbit satellites together
# Runs are staged on WSL's ext4 disk (/mnt drives can fail with ENOMEM under memory pressure) and
# copied when tab-sim's own completion marker ("Total simulation time" in its log) is present.
set -u
REPO=${1:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${TABSIM_PY:-$HOME/anaconda3/envs/tab-sim-3.13/bin/python}
SIM=$(dirname "$PY")/sim-vis
STAGE=$HOME/tabsim_staging
export DASK_NUM_WORKERS=2 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu

run() {  # run <name> <config-making command...>
    local name=$1; shift
    local dir=$STAGE/$name
    rm -rf "$dir" && mkdir -p "$dir"
    "$@" || return 1
    (cd "$dir" && "$SIM" -c "$dir/sim_config.yaml" > "$dir/sim.log" 2>&1)
    grep -E "Found|NORAD IDs|Adding|Maximum RFI Amp|Maximum Fringe|Recommended n_int|Total simulation time" "$dir/sim.log" | head -20
    if grep -qs "Total simulation time" "$dir"/out/*/log_sim_*.txt; then
        mkdir -p "$REPO/runs" && rm -rf "$REPO/runs/$name" && cp -r "$dir/out" "$REPO/runs/$name"
        echo "== $name copied to runs/$name"
    else
        echo "== $name: tab-sim did not complete; see $dir/sim.log"; tail -30 "$dir/sim.log"; return 1
    fi
}

run sbi_cal "$PY" "$REPO/pipeline/make_tabsim_config.py" "$STAGE/sbi_cal" ${ORBIT_CACHE:+--orbit-cache "$ORBIT_CACHE"} || exit 1
run sbi_showcase "$PY" "$REPO/pipeline/make_showcase_config.py" "$STAGE/sbi_cal" "$STAGE/sbi_showcase" || exit 1
