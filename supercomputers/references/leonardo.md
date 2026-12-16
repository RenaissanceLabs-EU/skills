# Leonardo (EuroHPC / CINECA, Bologna, Italy)

Sub-skill reference for operating **Leonardo** (CINECA's Booster NVIDIA A100 supercomputer).

## 1. System Status & Certificate Login (`step ssh`)

- **Official status page:** https://status.hpc.cineca.it/
- **User guide:** https://docs.hpc.cineca.it/hpc/leonardo.html
- **Login host:** `login.leonardo.cineca.it`
- **Authentication:** Leonardo uses **12-hour short-lived SSH certificates** issued via `step` (Smallstep CLI) + CINECA's 2FA/OIDC flow. You must refresh your certificate every 12 hours before `ssh leonardo` works:

```bash
# Refresh 12-hour CINECA SSH certificate (opens browser / 2FA):
step ssh login '<your-cineca-email>' --provisioner cineca-hpc

# Verify active certificate TTL:
ssh-add -L

# Connect:
ssh leonardo
```

Recommended `~/.ssh/config`:
```sshconfig
Host leonardo
  HostName login.leonardo.cineca.it
  User <your_cineca_user>
  ServerAliveInterval 60
  ServerAliveCountMax 5
  ControlMaster auto
  ControlPath ~/.ssh/sockets/%r@%h:%p
  ControlPersist 12h
```

---

## 2. Hardware, Partitions & Quotas

Each Leonardo **Booster** node has **4× NVIDIA A100 SXM4 (64 GB)** = `256 GB` GPU VRAM per node, 32 Intel Xeon Ice Lake cores, and 512 GB RAM.

| Partition | Scope | Typical Use |
| :--- | :--- | :--- |
| `boost_usr_prod` | Production GPU nodes (1–4 GPUs/node, multi-node) | Training, RLVR, evaluations |
| `boost_usr_prod` + `--qos=boost_qos_dbg` | Debug QoS (short walltime, ≤30m, fast queue) | Smoke tests, environment checks |
| `boost_usr_prod` + `--qos=boost_qos_lprod` | Large multi-node runs | Multi-node distributed training |

Check your budget / remaining GPU-hours:
```bash
saldo -b
```

---

## 3. Critical Leonardo Gotcha: Compute Nodes Are Offline!

**Leonardo compute nodes have NO outbound internet access.** Any script that tries to download a Hugging Face model, dataset, or `pip`/`uv` package inside `sbatch` will hang or fail with DNS/connection errors.

**Mandatory workflow:**
1. **On the login node** (or CINECA data mover), pre-download all models, datasets, and wheels into `$WORK` or `$SCRATCH`:
   ```bash
   export HF_HOME="$WORK/hf_cache"
   python3 -c "from huggingface_hub import snapshot_download; snapshot_download('org/model-id')"
   ```
2. **Inside every SLURM script**, force offline mode:
   ```bash
   export HF_HOME="$WORK/hf_cache"
   export HF_HUB_OFFLINE=1
   export TRANSFORMERS_OFFLINE=1
   export HF_DATASETS_OFFLINE=1
   ```
3. **Storage tiers:**
   - `$HOME`: small backed-up storage (scripts, dotfiles).
   - `$WORK` (`/leonardo_work/<project>`): large shared project storage (models, datasets, venvs, containers).
   - `$SCRATCH` (`/leonardo_scratch/large/userexternal/$USER` or `fast/<project>`): high-throughput scratch for checkpoints and temporary outputs (subject to 40-day purge).

---

## 4. SLURM Template (Leonardo Booster — 4× A100 64 GB, Offline-Safe)

```bash
#!/usr/bin/env bash
#SBATCH --job-name=leo-a100-job
#SBATCH --account=<cineca_project>
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
module purge
module load profile/deeplrn
module load cuda/12.3

export HF_HOME="$WORK/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${TMPDIR:-$SCRATCH}/triton_${SLURM_JOB_ID}"
mkdir -p "$TRITON_CACHE_DIR"

source "$WORK/venvs/<venv>/bin/activate"
python3 train.py
```
