#!/bin/bash
# Runs the service and starts it again whenever it ends: the process leaves by itself when the GPU fails or hangs.  Only
# wrong settings are final.  README.md lists the settings; options are those of upstream's api_server.py.
cd "$(dirname "$(realpath "$0")")/.." || exit 1
python=${INDEXTTS_PYTHON:-.venv/bin/python}
command -v "$python" >/dev/null || { echo "there is no $python; deploy/install.sh makes .venv" >&2 && exit 1; }
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} # NumPy would keep an idle thread for every core
# For large arrays NumPy asks for huge pages, and Linux can take many seconds to make them if its memory is in pieces
export NUMPY_MADVISE_HUGEPAGE=${NUMPY_MADVISE_HUGEPAGE:-0}
trap 'trap - TERM INT HUP; kill "$service" 2>/dev/null; wait "$service"; exit 0' TERM INT HUP
while true; do
    "$python" -m itts.server "$@" &
    service=$!
    wait "$service"
    status=$?
    [ $status != 2 ] || exit 2 # the settings are wrong, and the service has said why
    echo "$(date '+%F %T') the service ended with status $status; next start in 3 s"
    sleep 3
done
