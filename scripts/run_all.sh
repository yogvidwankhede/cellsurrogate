#!/bin/sh
# Reproduce every result, figure and table. About 45 minutes on an Apple M4 Max.
#   scripts/run_all.sh                        full run from configs/default.json
#   scripts/run_all.sh configs/smoke.json     two-minute end-to-end check, writes to build/
set -e
cd "$(dirname "$0")/.."
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="${PY:-python}"
CONFIG="${1:-configs/default.json}"
for stage in experiment active fidelity robustness speed intervals figures; do
  $PY -m "cellsurrogate.$stage" --config "$CONFIG"
done
if [ "$CONFIG" = configs/default.json ]; then
  $PY -m cellsurrogate.report
fi
