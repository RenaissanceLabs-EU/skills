# LUMI (EuroHPC / CSC, Kajaani, Finland)

Sub-skill reference for operating **LUMI** (AMD Instinct MI250X GPU supercomputer).

## 1. System Status & Login

- **Official status page:** https://status.lumi-supercomputer.eu/
- **Documentation:** https://docs.lumi-supercomputer.eu/
- **Login host:** `lumi.csc.fi` (SSH key auth — upload your `ed25519` public key via MyCSC).

```sshconfig
Host lumi
  HostName lumi.csc.fi
  User <your_lumi_user>
  IdentityFile ~/.ssh/<your_lumi_ed25519_key>
  IdentitiesOnly yes
  ServerAliveInterval 60
  ServerAliveCountMax 5
  ControlMaster auto
  ControlPath ~/.ssh/sockets/%r@%h:%p
  ControlPersist 12h
```

---

## 2. Hardware & Partitions

Each LUMI-G node has **4× AMD Instinct MI250X** packages = **8 logical GCDs** (`64 GB HBM2e` per GCD, `512 GB` GPU memory per node) and 64 AMD EPYC Trento cores.

| Partition | Allocation Unit | Typical Use |
| :--- | :--- | :--- |
| `dev-g` | 1–8 GCDs (short walltime, ≤3h) | Quick debugging, container smoke tests |
| `small-g` | 1–8 GCDs (`--gpus-per-node=1..8`, ~7 CPUs & 60 GB RAM per GCD) | Single-GCD evals, LoRA/GRPO, small vLLM serving |
| `standard-g` | Whole nodes (`--gpus-per-node=8`, `--exclusive`) | Multi-node pretraining, FSDP/DeepSpeed, large MoE |

Check your project quota and storage:
```bash
lumi-workspaces
```

---

## 3. Storage & Container Rules (Critical on LUMI)

- **Never install large Python venvs directly on `/project` or `/scratch` (Lustre metadata/inode limits)!** Always run PyTorch / `vLLM` / ROCm workloads inside a **Singularity / Apptainer `.sif` container** (or `cotainr` / LUMI AI Factory containers).
- **Storage tiers:**
  - `/flash/project_<id>/`: fast NVMe Lustre (best for active datasets, caches, eval runs; subject to purge policy).
  - `/scratch/project_<id>/`: large capacity Lustre (checkpoints, containers `.sif`).
  - `/projappl/project_<id>/`: small shared software/scripts (do not put datasets or checkpoints here).
- **Mandatory bind mounts for `singularity exec`:**
  ```bash
  -B /pfs,/scratch,/flash,/project,/projappl,/appl,/opt/cray,/var/spool/slurmd
  ```
- **GPU-to-CPU / NIC binding:** On multi-GCD `standard-g` jobs, set `ROCR_VISIBLE_DEVICES` and CPU affinity (`--cpu-bind`) per LUMI's `select_gpu` wrapper so each GCD talks to its local NUMA domain and Slingshot NIC.

---

## 4. SLURM Template (LUMI `small-g` — 1× MI250X GCD + Singularity)

```bash
#!/usr/bin/env bash
#SBATCH --job-name=lumi-vllm-eval
#SBATCH --account=project_<id>
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=/flash/project_<id>/users/$USER/logs/%x-%j.out
#SBATCH --error=/flash/project_<id>/users/$USER/logs/%x-%j.err

set -euo pipefail
module purge

ROOT="/flash/project_<id>/users/$USER/work"
CONTAINER="/scratch/project_<id>/containers/<rocm-pytorch>.sif"
mkdir -p "$ROOT/cache"/{hf,tmp,triton,vllm,xdg}

export HF_HOME="$ROOT/cache/hf"
export TMPDIR="$ROOT/cache/tmp"
export TRITON_CACHE_DIR="$ROOT/cache/triton"
export VLLM_CACHE_ROOT="$ROOT/cache/vllm"
export XDG_CACHE_HOME="$ROOT/cache/xdg"

srun singularity exec \
  -B /pfs,/scratch,/flash,/project,/projappl,/appl,/opt/cray,/var/spool/slurmd \
  "$CONTAINER" bash -c "
    set -euo pipefail
    python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
  "
```
