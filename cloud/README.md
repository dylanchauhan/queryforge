# Timing one 24 GB GPU

This launcher never creates a Pod. Use a dedicated Runpod Pod with a persistent
/workspace volume disk. A stop releases compute and can leave storage charges.
Do not use a Pod with other jobs. Keep the Mac connected for checkpoint pulls.

## Before renting

- Run `make validate` locally. The upload includes only the cleaned 2,000-row
  SFT JSONL, code, config and dependency pins. No validation, test, SQLite files,
  private keys or local model weights are sent.
- Add your SSH public key to Runpod. Choose one 24 GB RTX 4090 or 3090, a recent
  NVIDIA driver compatible with CUDA 12.8, Ubuntu with Python 3.11 or 3.12,
  full SSH over a public TCP port, and a 30 GB or larger volume disk mounted at
  /workspace. Use a PyTorch template with SSH enabled. Enable a provider-side
  stop timer if available. Account for startup and storage separately.
- After deployment, use the public IP, mapped SSH port and your existing key.
  Add an alias like this to your Mac's SSH config, substituting actual values.

```sshconfig
Host qf-pod
    HostName YOUR_POD_IP
    User root
    Port YOUR_PUBLIC_SSH_PORT
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    ServerAliveInterval 15
    ServerAliveCountMax 3
```

## Launch from the Mac

Connect once and verify the SSH host key. Check the Pod environment without printing secrets.

```sh
ssh qf-pod 'python3 -V; nvidia-smi; command -v curl rsync timeout; test -n "$RUNPOD_API_KEY" && test -n "$RUNPOD_POD_ID" && echo "Pod credentials present"'
```

If needed, install prerequisites inside the Pod with
`apt-get update && apt-get install -y python3-venv rsync curl coreutils`.
The launcher expects the Pod-scoped credentials in noninteractive SSH sessions.
If absent, use the template's environment forwarding for SSH. Never commit a key.

```sh
printf "Actual hourly USD rate: "
read -r HOURLY
POD=qf-pod HOURLY="$HOURLY" BUDGET=5 make timing
```

Set HOURLY to the rate on your deployment screen.
The remote process creates a virtualenv, installs the pinned training stack,
fetches the original Qwen checkpoint, and runs 10 optimizer steps with
eight questions per step. It writes a checkpoint, TensorBoard events, a dependency
snapshot, logs and stats.json. The Mac pulls updates every eight seconds into
runs/qf-timing-*. The remote job waits up to 60 seconds for the last transfer
and then requests a stop via the [Runpod API](https://docs.runpod.io/pods/manage-pods).
The stop trap runs on normal exit and errors after the remote script starts.

**Always verify Stopped in the console.** Stop manually if SSH setup, upload,
credentials, the stop API or job launch fails. A machine crash or SIGKILL can
prevent cleanup. The timeout covers setup and training after launch, with a
three-minute margin, capped at 30 minutes for timing. BUDGET is a runtime
guard, not a provider billing cap. If the Mac disconnects, recover output from
/workspace/qf-*/output on the next approved start.

## Reading the result

stats.json includes all 10 times, their mean, steady mean excluding the first
warmup step, peak allocated/reserved GiB, device and model revision. The SFT
projection multiplies steady time by 250 optimizer steps and the hourly rate.
It excludes startup, installation, checkpoint writes, GRPO and storage.
Review the projection before approving another rental. Full SFT uses
`make sft` with the same variables and a separately chosen remaining budget.
Checkpoint every 25 steps, keeping two on the Pod. The Mac retains prior pulls.
Use `tensorboard --logdir runs` in an environment with TensorBoard installed.
