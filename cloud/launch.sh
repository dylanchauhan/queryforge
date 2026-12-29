#!/bin/bash
# Mac client for an existing dedicated Runpod Pod. No deployment or payment API.
set -euo pipefail
job=${1:-timing}
: "${POD:?Use an SSH alias}" "${HOURLY:?Set USD per hour}" "${SPENT:?Set prior GPU spend in USD, including current startup}"
[[ "$POD" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ && "$HOURLY" =~ ^[0-9]+([.][0-9]+)?$ ]]
name=qf-$job-$(date -u +%Y%m%dT%H%M%SZ)
remote=/workspace/$name
dest=runs/$name
mkdir -p runs
mkdir "$dest"
limit=$(.venv/bin/python -m queryforge.transfer "$job" "$dest" "$HOURLY" "${BUDGET:-5}" "$SPENT")
if [[ $job == pilot || $job == grpo ]]; then
    : "${SFT_RUN:?Set path to the completed local SFT run directory}"
    for file in stats.json adapter/adapter_config.json adapter/adapter_model.safetensors; do
        test -f "$SFT_RUN/$file"
    done
fi
export RSYNC_RSH='ssh -o BatchMode=yes -o ConnectTimeout=10'
pod() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$POD" "$@"; }
echo "Check the console if preflight or launch fails. Local run: $dest"
pod "set -e; test -n \"\$RUNPOD_POD_ID\"; test -n \"\$RUNPOD_API_KEY\"; for t in rsync curl timeout python3; do command -v \$t; done; mkdir $remote; mkdir $remote/output $remote/init $remote/init/adapter"
rsync -az cloud/remote.sh "$POD:$remote/"
pod "cd $remote && { nohup bash remote.sh '$job' '$HOURLY' '$limit' >output/job.log 2>&1 </dev/null & }"
echo "Remote timeout ${limit}s. Verify Stopped after the transfer."
rsync -az --files-from="$dest/upload.txt" ./ "$POD:$remote/"
if [[ $job == pilot || $job == grpo ]]; then
    rsync -az "$dest/pool.jsonl" "$POD:$remote/"
    rsync -az "$SFT_RUN/stats.json" "$POD:$remote/init/"
    rsync -az "$SFT_RUN/adapter/"{adapter_config.json,adapter_model.safetensors} "$POD:$remote/init/adapter/"
fi
pod "touch $remote/uploaded"
pull() {
    rsync -rtz --timeout=90 --exclude='checkpoint-*' "$POD:$remote/output/" "$dest/" || return 1
    latest=$(pod "cd $remote/output && ls -dt checkpoint-*/trainer_state.json 2>/dev/null | head -1") || return 1
    if [[ $latest =~ ^checkpoint-([0-9]+)/trainer_state.json$ ]]; then
        # Mirror only a completed checkpoint into this job's dedicated, new directory.
        rsync -rtz --timeout=90 --delete "$POD:$remote/output/${latest%/*}/" "$dest/latest/" || return 1
    fi
}
while true; do
    if pull && test -f "$dest/exit-code"; then
        pull
        pod "touch $remote/received"
        tail -n 5 "$dest/job.log"
        echo "Check $dest and verify Stopped in Runpod."
        exit "$(cat "$dest/exit-code")"
    fi
    sleep 8
    if test "$SECONDS" -gt "$((limit+180))"; then
        echo "Check Pod status immediately. Transfer or stop unconfirmed." >&2
        exit 1
    fi
done
