#!/usr/bin/env bash
set -euo pipefail
task_gpu=${1:?Specify one idle GPU index}
shift
[[ "$task_gpu" =~ ^[0-7]$ ]] || exit 2
task_free=$(nvidia-smi --id="$task_gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
task_pids=$(nvidia-smi --id="$task_gpu" --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')
if [[ ! "$task_free" =~ ^[0-9]+$ ]] || (( task_free < 22000 )) || [[ -n "$task_pids" ]]; then
    echo "GPU $task_gpu occupied: free=$task_free MiB, PIDs=${task_pids:-none}" >&2
    exit 2
fi
task_scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${OPENPI_ROOT:?Set OPENPI_ROOT to the compatible OpenPI/NIAF checkout}"
cd "$OPENPI_ROOT"
if [[ -n $(ss -H -lnt 'sport = :8004') ]]; then
    echo '8004 already listens. Stop the previous task server in its foreground terminal first.' >&2
    exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$task_gpu"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${OPENPI_PYTHON:-$PWD/.venv/bin/python}" "$task_scripts/serve.py" --native-action-prefix "${PI05_NATIVE_ACTION_PREFIX:-27}" "$@"
