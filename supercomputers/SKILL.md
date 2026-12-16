---
name: supercomputers
description: "Operate European and Nordic AI supercomputers (NAISS Berzelius, EuroHPC LUMI, and EuroHPC Leonardo) reliably from the terminal or an AI coding agent. Use when checking live cluster/login-node system status, configuring SSH multiplexing or short-lived certificates, writing SLURM job scripts for multi-GPU training or vLLM inference, managing project/scratch/flash storage and Hugging Face caches, loading CUDA/ROCm toolchains, or debugging common HPC failures."
license: MIT
---

# `supercomputers` — European & Nordic AI Supercomputer Operations

Practical, field-tested reference and live status CLI for running AI training, reinforcement learning, and evaluation workloads on three major European GPU supercomputers:

| Cluster | Operator & Location | GPUs per Node | Auth & Login | Sub-Skill Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Berzelius** (Hopper & Ampere) | NAISS / NSC, Linköping University (SE) | 8× NVIDIA H200 (141 GB) / 8× A100 (40/80 GB) | Password + TOTP (SSH `ControlMaster`) | [references/berzelius.md](references/berzelius.md) |
| **LUMI** | EuroHPC / CSC, Kajaani (FI) | 4× AMD MI250X (8 GCDs × 64 GB HBM2e) | SSH key (`ed25519`) | [references/lumi.md](references/lumi.md) |
| **Leonardo** | EuroHPC / CINECA, Bologna (IT) | 4× NVIDIA A100 SXM4 (64 GB) | 12h `step ssh` certificate | [references/leonardo.md](references/leonardo.md) |

---

## 1. Check Live Cluster Status Before Debugging SSH

When SSH hangs, returns `Connection refused`, or prints *"This login node is currently not available"*, **always check the official status page and individual login nodes first** — running SLURM jobs are typically unaffected during login-node maintenance or emergency security closures.

Run the bundled zero-dependency status checker:

```bash
# Check live status pages + TCP port 22 reachability for all three clusters:
python3 scripts/cluster_status.py

# Check a single cluster:
python3 scripts/cluster_status.py --cluster berzelius
python3 scripts/cluster_status.py --cluster lumi
python3 scripts/cluster_status.py --cluster leonardo

# Machine-readable JSON output for agents/scripts:
python3 scripts/cluster_status.py --json
```

Official status pages:
- **Berzelius (NSC):** https://www.nsc.liu.se/systemstatus/
- **LUMI (CSC):** https://status.lumi-supercomputer.eu/
- **Leonardo (CINECA):** https://status.hpc.cineca.it/

---

## 2. Universal HPC-AI Rules (All Three Clusters)

1. **Use SSH `ControlMaster` multiplexing + non-interactive probes:**
   Configure `ControlMaster auto` + `ControlPersist 12h` in `~/.ssh/config` so agents and scripts reuse one authenticated session. Always guard automated commands with `ssh -o BatchMode=yes -o ConnectTimeout=5 <alias> true` so expired sessions fail cleanly instead of hanging on a password prompt. If a login node dies mid-session, clear the stale socket with `ssh -O exit <alias>`.
2. **Never put Hugging Face, `uv`, `pip`, `triton`, or `vllm` caches in `$HOME`:**
   Home directories have tight quotas (often 20–50 GB) and small inode limits. Always export `HF_HOME`, `UV_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_DIR`, and `VLLM_CACHE_ROOT` to project storage or node-local `$TMPDIR`.
3. **Pre-stage weights and packages on clusters with offline compute nodes:**
   Leonardo compute nodes have **no outbound internet access** — download Hugging Face snapshots, datasets, and wheels on the login node (or a data-transfer node) first, then set `HF_HUB_OFFLINE=1` inside SLURM jobs.
4. **Keep JIT compilers (`nvcc`, `CUDA_HOME`, `ninja`) on `PATH` for `vLLM` / FlashInfer / DeepGEMM:**
   Invoking `/path/to/venv/bin/vllm` directly without prepending `/path/to/venv/bin` to `PATH` and loading the cluster CUDA module causes `FileNotFoundError: 'ninja'` or disabled FlashInfer/DeepGEMM kernels.
5. **Check GPU-hour quotas before launching multi-node sweeps:**
   - Berzelius: `projinfo -p <project>`
   - LUMI: `lumi-workspaces`
   - Leonardo: `saldo -b`

---

## 3. Cluster Sub-Skills (Load When Targeting a Specific Cluster)

- **Berzelius (NAISS / NSC):** Read [references/berzelius.md](references/berzelius.md) for Hopper (`berzelius-hopper1`/`hopper2`, 8× H200 141 GB) vs. Ampere (`berzelius1`/`berzelius2`), `nsc.liu.se/systemstatus` triage, `buildenv-gcccuda` module loading, `/proj` & `$TMPDIR` layout, and ready-to-use SLURM templates.
- **LUMI (EuroHPC / CSC):** Read [references/lumi.md](references/lumi.md) for AMD MI250X (`small-g` / `standard-g` / `dev-g`), Singularity/ROCm containers, `/flash` vs `/scratch` vs `/projappl`, mandatory Cray bind mounts, and serving `vLLM` on 64 GB GCDs.
- **Leonardo (EuroHPC / CINECA):** Read [references/leonardo.md](references/leonardo.md) for `step ssh` 12-hour certificate login, `boost_usr_prod` (4× A100 64 GB), offline compute-node staging (`HF_HUB_OFFLINE=1`), `$WORK` / `$SCRATCH`, and `saldo -b`.
