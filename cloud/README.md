# One dedicated Runpod Pod

No command creates, rents or starts a Pod. Get approval before deployment.
Use a fresh Pod for this job. A stop releases its GPU and clears container disk.
Volume storage can still incur charges. Confirm **Stopped** in the console.

## Before starting the meter

Use the clean 300-question split from `make validate`. Local preflight rejects
a manifest that differs from `configs/clean.json`. Combined mode sends 2,000 SFT
rows and 20 validation rows per database across 15 databases, plus those 15
SQLite files. Its timing gate projects 900 validation generations across three
variants. The 1,500 Spider GRPO rows are reserved for separate jobs. On this Mac run `make test` and check that
`data/clean/manifest.json` exists. New clones need the data preparation steps in
the main README first. Check the exact local upload plan without contacting Runpod.

```sh
bash scripts/check-upload.sh
```

This stages the exact allowlist in a disposable local folder and runs all 300
reference queries against those copies. It cannot launch a job. Confirm 2,000 SFT
rows, 300 validation rows, 15 databases and 900 planned predictions. The remote
script verifies pinned hashes and split sizes again before dependency installation.
For the real job, choose one 24 GB RTX 4090 or 3090, Linux x86-64 with an NVIDIA
driver supporting CUDA 12.8, at least 30 GB of /workspace volume disk, Python 3.11
with venv, rsync, timeout and curl. Enable public TCP SSH and a separate stop timer
if available. Add your SSH public key to Runpod before deployment. Configure
the following Mac SSH alias with the mapped public endpoint.

```sshconfig
Host qf-pod
    HostName YOUR_POD_IP
    Port YOUR_PUBLIC_SSH_PORT
    User root
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    ServerAliveInterval 15
    ServerAliveCountMax 3
```

## Launch once approved

Verify the SSH host key. Check non-interactive credentials without printing them.

```sh
ssh qf-pod 'python3 -V; nvidia-smi; command -v curl rsync timeout; test -n "$RUNPOD_API_KEY" && test -n "$RUNPOD_POD_ID" && echo "Pod credentials present"'
```

If missing, use a template that forwards the Pod-scoped credentials in SSH sessions.
Stop manually if setup fails. Never put keys in this project.

```sh
printf "Actual USD/hour (e.g. 0.50): "; read -r HOURLY
printf "Total USD spent so far including startup: "; read -r SPENT
POD=qf-pod HOURLY="$HOURLY" SPENT="$SPENT" BUDGET=5 make combined
```

Use actual charges rounded up, including earlier jobs and setup. One job at a time.
Combined mode rejects BUDGET above $5. The launcher checks SPENT + BUDGET <= 20 and reserves three minutes of the
job budget for shutdown. A remote wall clock covers transfer, installation,
training and evaluation, capped at 30 minutes for timing or pilot and four hours
otherwise. The guard is an estimate. Storage, provider delays, a broken API or
a failure before the stop trap starts can exceed it. Keep the console open.

## What happens

1. SSH starts a detached script with an exit trap before training data upload.
   Only files on the allowlist are sent, plus the selected prompt pool and SFT
   initialization files for reinforcement learning. The CPU workflow uses the
   same direct dependency pins with the CPU PyTorch wheel. GPU jobs install
   PyTorch 2.7.1 cu128, run pip check and record the resolved environment.
2. Combined mode warms up CUDA and times two validation generations, then trains on the full
   schedule. At optimizer step 10 it writes timing.json and a checkpoint.
   The projection uses the mean of steps 2–10, remaining steps, a forecast
   for three validation passes scaled to at least 64 generated tokens, a 1.5x
   safety factor and 90 seconds. It compares this with the time left after
   setup. A failed gate stops with stats.json complete=false. A pass keeps
   the optimizer and scheduler intact, saves the final adapter and scores
   base, two-shot base and SFT on the same validation IDs. Each pass uses
   greedy BF16 Transformers generation with one beam, no sampling and 256
   new tokens maximum. The final check compares the ordered IDs, demonstration
   IDs, output limits and base/SFT prompts. Look for 900 verified predictions.
   stats.json complete=true means training finished. Check the job exit code
   and validation files separately before claiming evaluation success.
3. The Mac pulls output every eight seconds into runs/qf-combined-*. Only
   the newest completed checkpoint is mirrored in latest/ per job. Keep that
   subfolder exclusively for the mirror. The final adapter, logs, predictions
   and metrics are separate. TensorBoard reads the events directory.
4. The remote trap allows up to 60 seconds for the final sync, then posts
   the stop action to /v2/pods/{id}/action and retries on failure. If the
   Mac disconnects the job can continue until timeout. Recover any unsynced
   files from /workspace on a later approved start. A crash or SIGKILL may
   prevent the trap. Check the console even if the Mac command succeeded.

## Other jobs

- `make timing` stops at 10 updates. Use the same environment variables.
  Its learning-rate schedule is short. Do not use its weights as final SFT.
- `make pilot` adds SFT_RUN pointing to the **run directory** containing
  stats.json and adapter/. It screens 32 training candidates and optimizes
  on prompts solved one to three times in four attempts. If none qualify,
  the job stops. Review screen.jsonl, selection.json, samples.jsonl and events.
- `make grpo` is a separate, explicitly approved 150-step experiment from
  the same SFT adapter with 256 candidates. It does not resume the pilot.
  Recheck SPENT and the pilot speed first. No pilot triggers it automatically.
- For a separate GPU comparison with validation files available, run
  `PYTHONPATH=src python -m queryforge.backend --sft SFT_RUN/adapter --grpo RL_RUN/adapter --out NEW_DIR`.
  The GRPO delta requires the underlying SFT delta. Use the original base revision.
  Never mix the Mac F16 scores with these paired BF16 scores.

[Runpod stop API](https://docs.runpod.io/pods/manage-pods) ·
[PyTorch wheel index](https://pytorch.org/get-started/previous-versions/) ·
[TRL 0.22.2 source](https://github.com/huggingface/trl/tree/v0.22.2)

## Planning estimate for the first run

This is a planning scenario, not a 4090 measurement. Allow 10–20 minutes for
startup, transfer and installation, 250 updates at 0.5–2 seconds each, 900
generations at 0.3–1.5 seconds each, and 3–8 minutes for overhead, sync and
shutdown. That gives roughly 20–60 minutes. At $0.89/hour, compute alone
would be about $0.30–$0.89. Use the price shown for your Pod. With a $5 job
budget and that rate the four-hour runtime limit binds before the price
limit. Time spent setting up the Pod manually and ongoing disk charges are
outside the remote timer. Set a separate provider stop timer where available.

Inspect the synced run from another Mac terminal with
`tail -f runs/qf-combined-YYYYMMDDTHHMMSSZ/job.log` using the actual folder
printed at launch. Check timing.json for proceed, validation_rows and
predictions. After a successful pass, expect validation/base.jsonl,
validation/few.jsonl and validation/sft.jsonl plus matching .metrics.json
files. Verify 300 lines in each JSONL and exit-code 0. Do not use the training
completion flag as a substitute for console stop confirmation.
