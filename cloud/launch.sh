#!/bin/bash
# Mac-side launcher for an already-running dedicated Pod with a full SSH endpoint.
set -euo pipefail
job=${1:-timing}
: "${POD:?Set POD to an SSH config alias}" "${HOURLY:?Set HOURLY to USD per hour}"
[[ "$POD" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
[[ "$job" == timing || "$job" == sft ]]
limit=$(python3 - "$HOURLY" "$job" "${BUDGET:-5}" <<'PY'
import sys
price, job, budget = sys.argv[1:]
assert 0 < float(price) <= 20 and 0 < float(budget) <= 20
seconds = min(1800 if job == "timing" else 14400, int(3600*float(budget)/float(price))-180)
if seconds < 180:
    raise SystemExit("Budget too small for setup and stop margin")
print(seconds)
PY
)
name=qf-$job-$(date -u +%Y%m%dT%H%M%SZ)
remote=/workspace/$name
local_dir=runs/$name
mkdir -p "$local_dir"
export RSYNC_RSH='ssh -o BatchMode=yes -o ConnectTimeout=10'
echo "Syncing to $local_dir. If setup fails before launch, stop the Pod manually."
ssh -o BatchMode=yes "$POD" "set -e; test -n \"\$RUNPOD_POD_ID\"; test -n \"\$RUNPOD_API_KEY\"; command -v rsync curl timeout python3; mkdir $remote; mkdir $remote/output"
rsync -azR --exclude '__pycache__' src/queryforge configs/sft.json cloud/requirements.txt \
    cloud/remote.sh data/clean/sft.jsonl "$POD:$remote/"
ssh "$POD" "cd $remote && { nohup bash cloud/remote.sh '$job' '$HOURLY' '$limit' >output/job.log 2>&1 </dev/null & }"
echo "Launched. Timeout ${limit}s. Verify the Pod stops in the Runpod console."
pull() { rsync -az --timeout=90 "$POD:$remote/output/" "$local_dir/"; }
while true; do
    if pull && test -f "$local_dir/exit-code"; then
        pull
        ssh "$POD" "touch $remote/received"
        tail -n 5 "$local_dir/job.log"
        echo "Check $local_dir and confirm the Pod is stopped."
        exit "$(cat "$local_dir/exit-code")"
    fi
    sleep 8
    if test "$SECONDS" -gt "$((limit+180))"; then
        echo "Connection or sync failed. Check Pod status immediately." >&2
        exit 1
    fi
done
