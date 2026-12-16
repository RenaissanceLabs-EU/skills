# Berzelius (NAISS / NSC, Linköping University)

Sub-skill reference for operating **Berzelius** (Hopper H200 and Ampere A100 partitions).

## 1. System Status & Login Nodes

- **Official status page:** https://www.nsc.liu.se/systemstatus/
  Always check this first if SSH hangs, refuses connection, or prints *"This login node is currently not available"*. During emergency kernel patches or maintenance, NSC may temporarily close login nodes while **running compute jobs remain unaffected**.
- **Login hostnames:**
  - **Hopper (load balancer):** `berzelius-hopper.nsc.liu.se`
  - **Hopper (fixed nodes):** `berzelius-hopper1.nsc.liu.se`, `berzelius-hopper2.nsc.liu.se`
  - **Ampere (load balancer):** `berzelius.nsc.liu.se`
  - **Ampere (fixed nodes):** `berzelius1.nsc.liu.se`, `berzelius2.nsc.liu.se`

### Recommended `~/.ssh/config` (with fallback to `hopper2`)

```sshconfig
Host berzelius
  HostName berzelius-hopper.nsc.liu.se

Host berzelius-hopper1
  HostName berzelius-hopper1.nsc.liu.se

Host berzelius-hopper2
  HostName berzelius-hopper2.nsc.liu.se

Host berzelius-ampere
  HostName berzelius.nsc.liu.se

Host berzelius berzelius-hopper1 berzelius-hopper2 berzelius-ampere
  User <your_nsc_user>
  ServerAliveInterval 60
  ServerAliveCountMax 5
  ControlMaster auto
  ControlPath ~/.ssh/sockets/%r@%h:%p
  ControlPersist 12h
```

Create `~/.ssh/sockets` (`mkdir -p ~/.ssh/sockets && chmod 700 ~/.ssh/sockets`). If a login node restarts and leaves a wedged socket (`ssh` exits `255` even though `ssh -O check berzelius` says `Master running`), reset it:

```bash
ssh -O exit berzelius
ssh berzelius-hopper2
```

---

## 2. Hardware & Partitions

| Partition | GPUs per Node | VRAM / GPU | Total Node VRAM | Typical Use |
| :--- | :--- | :---: | :---: | :--- |
| `berzelius-hopper` | 8× NVIDIA H200 SXM | 141 GB | 1,128 GB | Single-GPU 9B–35B GRPO/vLLM, 8-GPU 70B–763B TP=8 serving & training |
| `berzelius` (Ampere) | 8× NVIDIA A100 | 40 GB / 80 GB (`fat`) | 320 / 640 GB | Standard GPU training, embeddings, ASR |

---

## 3. Storage, Quotas & Environment Gotchas

- **Check allocation & GPU-hours:**
  ```bash
  projinfo -p <project_account>
  ```
- **Storage layout:**
  - `$HOME`: small quota — keep only dotfiles, `~/.ssh`, and lightweight scripts.
  - `/proj/<project>/users/$USER/`: high-capacity shared project storage for models, datasets, logs, and `HF_HOME`.
  - `${TMPDIR:-/tmp}`: fast node-local NVMe scratch — always put `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_DIR`, and `VLLM_CACHE_ROOT` here so JIT compilation never hammers the shared filesystem or fills `$HOME`.
- **CUDA & `ninja` for `vLLM` / FlashInfer / DeepGEMM:**
  On Berzelius Hopper, always load the CUDA module and prepend your venv `bin/` to `PATH` (otherwise `vLLM` workers fail during FlashInfer/DeepGEMM warmup with `FileNotFoundError: 'ninja'` or missing `nvcc`):
  ```bash
  module load buildenv-gcccuda/12.9.1-gcc11
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  export PATH="/proj/<project>/users/$USER/cache/venvs/<venv>/bin:$PATH"
  ```
- **Fast Hugging Face downloads:** Set `export HF_XET_HIGH_PERFORMANCE=1` (preferred over deprecated `HF_HUB_ENABLE_HF_TRANSFER`).

---

## 4. SLURM Template (Berzelius Hopper — 1× or 8× H200)

```bash
#!/usr/bin/env bash
#SBATCH --job-name=my-h200-job
#SBATCH --account=<project_account>
#SBATCH --partition=berzelius-hopper
#SBATCH --nodes=1
#SBATCH --gpus=1          # or 8 for full-node TP=8
#SBATCH -c 14             # ~14 CPUs per GPU (112 for 8 GPUs)
#SBATCH --mem=180G        # or --mem=0 for full node
#SBATCH --time=04:00:00
#SBATCH --output=/proj/<project>/users/$USER/logs/%x-%j.out
#SBATCH --error=/proj/<project>/users/$USER/logs/%x-%j.err

set -euo pipefail
BASE="/proj/<project>/users/$USER"
VENV="$BASE/cache/venvs/<venv>/bin"

module load buildenv-gcccuda/12.9.1-gcc11 || true
if command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi
export PATH="$VENV:$PATH"
export HF_HOME="$BASE/cache/hf"
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

LOCAL_CACHE="${TMPDIR:-/tmp}/${USER}_cache_${SLURM_JOB_ID:-local}"
mkdir -p "$LOCAL_CACHE"/{triton,inductor,flashinfer,vllm}
export TRITON_CACHE_DIR="$LOCAL_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_CACHE/inductor"
export FLASHINFER_WORKSPACE_DIR="$LOCAL_CACHE/flashinfer"
export VLLM_CACHE_ROOT="$LOCAL_CACHE/vllm"
```

Useful monitoring commands:
```bash
squeue -u $USER -o "%.10i %.22j %.4t %.10M %.10l %.14R %.20S"
sacct -j <jobid> --format=JobID,JobName%22,State,ExitCode,Elapsed,Start,End -n
```
