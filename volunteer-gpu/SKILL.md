---
name: volunteer-gpu
description: Donate idle GPU compute (workstations, cloud VMs, or SLURM/Apptainer HPC clusters) to open AI benchmarks and open science. Includes a complete, battle-tested active path for the EuroEval Volunteer Worker (Docker and rootless Apptainer + SLURM with hard GPU-hour budget caps and strict container isolation), a catalog of open-science GPU volunteer initiatives (Folding@home, BOINC, AI Horde, Petals, and open benchmark PR donations), and a zero-dependency helper CLI for humans and agents.
---

# Volunteer GPU (`volunteer-gpu`)

Donate idle GPU hours — from a single lab workstation or cloud VM to a national SLURM HPC cluster — to open AI evaluation and open science, with **hard budget caps**, **strict container isolation**, and **clear step-by-step paths for both humans and coding agents**.

## Quickstart

```bash
# 1. List available volunteer GPU initiatives and active recipes
python3 scripts/volunteer_gpu.py list

# 2. Plan a hard-capped GPU-hour donation and inspect local GPU/container tools
python3 scripts/volunteer_gpu.py plan --budget-hours 48 --wave-hours 24 --gpus 1

# 3. Generate isolated EuroEval volunteer worker scripts (HPC SLURM + Apptainer)
python3 scripts/volunteer_gpu.py init-euroeval \
  --runtime slurm-apptainer \
  --out-dir ./euroeval-worker \
  --budget-hours 48 --wave-hours 24 \
  --account YOUR_SLURM_ACCOUNT

# 4. Or generate a Docker setup for a single GPU workstation / VM
python3 scripts/volunteer_gpu.py init-euroeval \
  --runtime docker \
  --out-dir ./euroeval-worker

# 5. Audit any volunteer worker script for isolation & budget-cap hygiene
python3 scripts/volunteer_gpu.py verify-isolation --script ./euroeval-worker/slurm_euroeval_volunteer_worker.sh
```

## Catalog of Volunteer GPU Initiatives

| Initiative | Domain | Status in This Skill | Supported Hardware | Typical Runtime | Entry Point |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[EuroEval Volunteer Worker](https://euroeval.com)** | Open European LLM evaluation (20+ languages) | **Active Recipe (Docker + SLURM/Apptainer)** | NVIDIA GPU (24–141 GB VRAM; A100/H100/H200/4090) | Docker or Apptainer/Singularity | `ghcr.io/euroeval/euroeval-worker:latest` |
| **[Folding@home](https://foldingathome.org)** | Protein folding & biomedical simulation | External Guide | NVIDIA, AMD, Apple Silicon, CPU | Native `fah-client` or Docker | `foldingathome.org/start-folding/` |
| **[BOINC](https://boinc.berkeley.edu)** (Einstein@Home, GPUGRID, MilkyWay@home, PrimeGrid) | Astrophysics, molecular dynamics, math | External Guide | NVIDIA, AMD, OpenCL, CPU | Native `boinc-client` or Docker | `boinc.berkeley.edu` |
| **[AI Horde](https://aihorde.net)** | Open-weight image & LLM inference for community tools | External Guide | NVIDIA / ROCm (8–80 GB VRAM) | Docker / `horde-worker-reGen` | `aihorde.net` |
| **[Petals](https://petals.dev)** | Distributed open-weight LLM swarm hosting | External Guide | NVIDIA GPU (≥16 GB VRAM) | Python / Docker (`petals`) | `petals.dev` |
| **Open Benchmark PR Donations** ([MTEB](https://github.com/embeddings-benchmark/results), [EuroEval](https://github.com/EuroEval/EuroEval)) | Run official suites locally and submit verified JSONL/JSON PRs | Workflow Guide | Any CUDA / ROCm / Apple Silicon GPU | `mteb`, `euroeval`, `sv-eval` | Official benchmark GitHub repos |

## Active Path 1: EuroEval Volunteer Worker

[EuroEval](https://euroeval.com) — created and maintained by **Dan Saattrup Nielsen** — is the flagship open evaluation benchmark and leaderboard for European language models across 20+ languages. Maintaining fair, reproducible, open evaluations across dozens of languages and newly released models takes substantial GPU compute; Dan built the community `euroeval-worker` infrastructure so researchers, labs, and HPC centers can donate idle GPU hours to help clear the evaluation queue. Each volunteer worker leases one benchmark task at a time from the EuroEval broker, runs it locally in an isolated container, and uploads only the evaluation metrics.

### Agent vs. Human Responsibilities

- **Agent can automate:** pulling/building the container image, generating isolated scripts, running the GPU health check, verifying container isolation flags, submitting budget-capped SLURM waves, and monitoring logs.
- **Human must do once (20 seconds):** complete the interactive GitHub App device sign-in (`--once`) in a terminal so the worker can store its volunteer token in `state.json`. Never bypass or automate browser/device auth on the user's behalf.

### Option A: HPC Cluster (SLURM + Rootless Apptainer / Singularity)

No Docker daemon or root privileges required.

#### 1. Pull the container image (login node)

```bash
mkdir -p ./euroeval-worker/logs ./euroeval-cache
apptainer pull ./euroeval-worker/euroeval-worker.sif \
  docker://ghcr.io/euroeval/euroeval-worker:latest
```

#### 2. Verify GPU & runtime inside the container (1-minute SLURM health check)

Run a quick 5-minute GPU job to confirm PyTorch, CUDA, and vLLM see the allocated GPU cleanly:

```bash
apptainer exec --nv --pwd /cache --cleanenv --containall --no-home \
  -B /path/to/euroeval-cache:/cache \
  -B /tmp:/tmp \
  /path/to/euroeval-worker/euroeval-worker.sif \
  python3 -c "import torch, vllm; print(torch.cuda.get_device_name(0), torch.__version__, vllm.__version__)"
```

#### 3. One-time interactive GitHub App sign-in (login node)

Run `--once` interactively once to authorize your GitHub account and persist `state.json` inside `/cache`. Always pass `--server https://api.euroeval.com/api/worker` and `--pwd /cache`:

```bash
apptainer run --pwd /cache --cleanenv --containall --no-home \
  -B /path/to/euroeval-cache:/cache \
  -B /tmp:/tmp \
  /path/to/euroeval-worker/euroeval-worker.sif \
  --server https://api.euroeval.com/api/worker \
  --state-dir /cache --once
```

Once the device code prompt succeeds and `state.json` is written to `/path/to/euroeval-cache`, you can press `Ctrl-C` if you do not want to run an evaluation on the login node.

#### 4. Submit budget-capped headless SLURM waves

To donate a strict budget (for example **48 GPU-hours** as two chained 24-hour 1-GPU waves), use `--dependency=afterany:$J1` so Wave 2 starts only after Wave 1 finishes and total spend is hard-capped at `2 × 24h = 48 GPU-h`:

```bash
#!/bin/bash
#SBATCH --job-name=euroeval-volunteer
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/euroeval-volunteer-%j.out
#SBATCH --error=logs/euroeval-volunteer-%j.err

set -euo pipefail

CACHE_DIR="/path/to/euroeval-cache"
SIF="/path/to/euroeval-worker/euroeval-worker.sif"
mkdir -p "$CACHE_DIR" logs

apptainer run --nv --pwd /cache --cleanenv --containall --no-home \
  -B "${CACHE_DIR}:/cache" \
  -B /tmp:/tmp \
  --env HF_HOME=/cache/hf \
  --env VLLM_CACHE_ROOT=/cache/vllm \
  --env EUROEVAL_CACHE_DIR=/cache/euroeval \
  "$SIF" \
  --server https://api.euroeval.com/api/worker \
  --state-dir /cache
```

Submit two chained 24h waves (`48 GPU-h` hard cap):

```bash
J1=$(sbatch --parsable slurm_euroeval_volunteer_worker.sh)
J2=$(sbatch --parsable --dependency=afterany:${J1} slurm_euroeval_volunteer_worker.sh)
echo "Submitted EuroEval volunteer waves: Wave1=${J1} Wave2=${J2} (48 GPU-h cap)"
```

### Option B: Workstation or Cloud VM (Docker + NVIDIA Container Toolkit)

```bash
mkdir -p ./euroeval-cache

# 1. One-time interactive GitHub App device sign-in
docker run --rm -it \
  -v "$PWD/euroeval-cache:/cache" \
  ghcr.io/euroeval/euroeval-worker:latest \
  --server https://api.euroeval.com/api/worker \
  --state-dir /cache --once

# 2. Run headless with GPU access (add timeout or stop container when your budget is reached)
docker run -d --name euroeval-volunteer --gpus all \
  --restart unless-stopped \
  -v "$PWD/euroeval-cache:/cache" \
  -e HF_HOME=/cache/hf \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e EUROEVAL_CACHE_DIR=/cache/euroeval \
  ghcr.io/euroeval/euroeval-worker:latest \
  --server https://api.euroeval.com/api/worker \
  --state-dir /cache
```

### Battle-Tested Gotchas (Read Before Running)

- **Broker `HTTP 403` error:** Older/default worker images point to `https://euroeval.com/api/worker`, which can be blocked by a web firewall (`HTTP 403`). Always pass `--server https://api.euroeval.com/api/worker`.
- **No `--non-interactive` flag:** Do not pass `--non-interactive` to `euroeval-worker` — it is not a recognized CLI argument and will exit immediately. Once `state.json` exists in `--state-dir /cache`, headless SLURM/Docker runs authenticate automatically without prompts.
- **`chdir /home/...: no such file or directory` warning:** When combining `--containall --no-home` in Apptainer, always add `--pwd /cache` so the container starts inside the mounted cache directory.
- **No `HF_TOKEN` needed unless evaluating gated models:** Public open-weight models evaluate without a Hugging Face token; only pass a read-only `HF_TOKEN` if you explicitly want to evaluate gated repositories.

## Security & Cluster Isolation Model

A common question from HPC administrators and researchers is: *"Can a volunteer worker see other jobs, users, or project files on our cluster?"*

With the Apptainer + SLURM configuration above, the answer is **no**:

- **Filesystem isolation (`--containall --no-home`):** The worker cannot see `$HOME`, SSH keys, `.netrc`, or any project storage outside the single empty directory explicitly bind-mounted to `/cache`.
- **Environment isolation (`--cleanenv`):** Host environment variables (API tokens, SLURM secrets, credentials) are stripped before the container starts.
- **Immutable runtime (`.sif`):** The Singularity Image Format file is mounted read-only.
- **Job & GPU isolation (SLURM cgroups):** The container runs as your unprivileged user inside SLURM's cgroup/GPU allocation (`CUDA_VISIBLE_DEVICES`). It cannot inspect, signal, or access GPUs belonging to other cluster jobs.
- **Hard budget cap (`--time` + chained waves):** SLURM enforces walltime termination, guaranteeing donated compute never exceeds your chosen GPU-hour cap.

Run `python3 scripts/volunteer_gpu.py verify-isolation --script <your_script>` before submitting to verify all isolation and cap checks pass.

## Other Volunteer GPU Paths (Quick Reference)

### Folding@home (Biomedical & Protein Dynamics)
Best for consumer GPUs, Apple Silicon, or idle workstations with intermittent uptime. Runs via `fah-client` or Docker (`ghcr.io/foldingathome/fah-client`) with configurable power/GPU limits (`low` / `medium` / `full`) and team attribution.

### BOINC (Astronomy, Physics & Math)
Best for long-running background donations where you want to split compute across multiple open-science projects (e.g., Einstein@Home, GPUGRID, MilkyWay@home, PrimeGrid) using percentage resource shares and schedule windows.

### AI Horde & Petals (Open-Weight Community Inference)
Best for researchers with 16–80 GB GPUs who want to serve open-weight LLMs or diffusion models to community tools and open benchmarks without managing their own public API gateway.

### Direct Open-Benchmark PR Donations (MTEB / EuroEval)
When a benchmark has no volunteer worker daemon (such as [MTEB](https://github.com/embeddings-benchmark/results)), you can still donate GPU hours by running the official harness on newly released open-weight models and opening a verified results PR with sanitized metadata and harness versions.
