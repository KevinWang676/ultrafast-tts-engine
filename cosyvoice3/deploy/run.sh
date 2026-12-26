#!/bin/bash
# Runs the service and starts it again whenever it ends: the process leaves by itself when the GPU fails or hangs.
# README.md lists the settings.
cd "$(dirname "$(realpath "$0")")/.." || exit 1
python=${COSYVOICE_PYTHON:-.venv/bin/python}
command -v "$python" >/dev/null || { echo "there is no $python; deploy/install.sh makes .venv" >&2 && exit 1; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} # NumPy and SciPy would start a thread for every core, to no use here
trap 'trap - TERM INT HUP; kill "$service" 2>/dev/null; wait "$service"; exit 0' TERM INT HUP
while true; do
    "$python" -m cv3.server &
    service=$!
    wait "$service"
    status=$?
    echo "$(date '+%F %T') the service ended with status $status; next start in 3 s"
    sleep 3
done
