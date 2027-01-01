#!/bin/bash
# Run detached on a dedicated Runpod Pod. Never put credentials in the synced directory.
set -euo pipefail
: "${RUNPOD_POD_ID:?Missing pod ID}" "${RUNPOD_API_KEY:?Missing pod-scoped key}"
stop_pod() {
    for delay in 1 3 10; do
        curl -fsS --max-time 15 -X POST \
            "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
            -H "Authorization: Bearer $RUNPOD_API_KEY" \
            -H 'Content-Type: application/json' -d '{"action":"stop"}' && return 0
        sleep "$delay"
    done
    runpodctl pod stop "$RUNPOD_POD_ID"
}
finish() {
    rc=$?
    trap - EXIT
    set +e
    echo "$rc" > output/exit-code
    # Wait up to one minute for a final Mac pull. Preserve /workspace if disconnected.
    for n in {1..30}; do
        test -e received && break
        sleep 2
    done
    stop_pod || echo 'Automatic stop failed. Stop the Pod in the console immediately.'
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM INT
job=$1
rate=$2
limit=$3
export QF_DEADLINE=$(( $(date +%s) + limit ))
export HF_HOME=/workspace/qf-cache PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0
# Runpod may enable an optional downloader outside our isolated venv.
export HF_HUB_ENABLE_HF_TRANSFER=0
export PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
timeout -k 15s "${limit}s" bash -eu -c '
  # Install the stop trap before the data transfer. A lost SSH session cannot
  # leave a waiting job running indefinitely.
  until test -f uploaded; do sleep 1; done
  if [ "$1" = grpo ]; then
      python3 -m queryforge.preflight --grpo
  elif [ "$1" = combined ]; then
      python3 -m queryforge.preflight
  fi
  python3 -m venv /workspace/qf-venv
  source /workspace/qf-venv/bin/activate
  python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
  python -m pip install -r cloud/requirements.txt
  python -m pip check
  python -m pip freeze > output/environment.txt
  case "$1" in
    pilot|grpo)
      python -m queryforge.grpo "$1" --output output --sft init/adapter
      if [ "$1" = grpo ]; then
          python -m queryforge.backend --sft init/adapter --grpo output/adapter --out output/validation
      fi
      ;;
    *) python -m queryforge.train "$1" --hourly "$2" --deadline "$QF_DEADLINE" --output output ;;
  esac
' _ "$job" "$rate"
