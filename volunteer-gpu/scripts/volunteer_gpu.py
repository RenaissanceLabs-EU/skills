#!/usr/bin/env python3
"""Zero-dependency CLI for planning, generating, and auditing volunteer GPU donations.

Supports both human operators and coding agents:
  - list: catalog of open-science and open-AI volunteer GPU initiatives
  - plan: compute hard-capped wave schedules and inspect local GPU/container tools
  - init-euroeval: generate isolated SLURM+Apptainer or Docker scripts for EuroEval
  - verify-isolation: audit a volunteer worker script for security & budget hygiene
"""

import argparse
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

EUROEVAL_IMAGE = "ghcr.io/euroeval/euroeval-worker:latest"
EUROEVAL_BROKER_URL = "https://api.euroeval.com/api/worker"

CATALOG = [
    {
        "id": "euroeval",
        "name": "EuroEval Volunteer Worker",
        "domain": "Open European LLM evaluation (20+ languages)",
        "status": "active-recipe",
        "hardware": "NVIDIA GPU (24-141 GB VRAM; A100/H100/H200/4090)",
        "runtimes": ["slurm-apptainer", "docker"],
        "url": "https://euroeval.com",
        "image": EUROEVAL_IMAGE,
        "notes": "Created and maintained by Dan Saattrup Nielsen. Leases official EuroEval tasks one at a time and uploads only metrics. Requires one-time GitHub App device sign-in.",
    },
    {
        "id": "folding-at-home",
        "name": "Folding@home",
        "domain": "Protein dynamics & biomedical research",
        "status": "external-guide",
        "hardware": "NVIDIA, AMD, Apple Silicon, CPU",
        "runtimes": ["docker", "native"],
        "url": "https://foldingathome.org/start-folding/",
        "image": "ghcr.io/foldingathome/fah-client",
        "notes": "Supports power profiles (low/medium/full) and team IDs.",
    },
    {
        "id": "boinc",
        "name": "BOINC (Einstein@Home, GPUGRID, MilkyWay@home, PrimeGrid)",
        "domain": "Astrophysics, molecular dynamics, mathematics",
        "status": "external-guide",
        "hardware": "NVIDIA, AMD, OpenCL, CPU",
        "runtimes": ["docker", "native"],
        "url": "https://boinc.berkeley.edu",
        "image": "boinc/client",
        "notes": "Fine-grained per-project resource shares and time-of-day scheduling.",
    },
    {
        "id": "ai-horde",
        "name": "AI Horde",
        "domain": "Crowdsourced open-weight image & LLM inference",
        "status": "external-guide",
        "hardware": "NVIDIA / ROCm (8-80 GB VRAM)",
        "runtimes": ["docker", "native"],
        "url": "https://aihorde.net",
        "image": None,
        "notes": "Serve open-weight models to community apps and earn kudos priority.",
    },
    {
        "id": "petals",
        "name": "Petals",
        "domain": "Distributed open-weight LLM swarm hosting",
        "status": "external-guide",
        "hardware": "NVIDIA GPU (>=16 GB VRAM)",
        "runtimes": ["docker", "python"],
        "url": "https://petals.dev",
        "image": None,
        "notes": "Host transformer blocks of large open-weight models for open research.",
    },
    {
        "id": "benchmark-pr",
        "name": "Open Benchmark PR Donations (MTEB / EuroEval)",
        "domain": "Official benchmark result PRs for newly released open models",
        "status": "workflow-guide",
        "hardware": "Any CUDA / ROCm / Apple Silicon GPU",
        "runtimes": ["python", "slurm"],
        "url": "https://github.com/embeddings-benchmark/results",
        "image": None,
        "notes": "Run official harnesses locally and submit sanitized result files via GitHub PR.",
    },
]


def detect_environment():
    """Probe local GPU and container/scheduler tooling without failing."""
    tools = {}
    for cmd in ("nvidia-smi", "docker", "apptainer", "singularity", "sbatch"):
        tools[cmd] = shutil.which(cmd) is not None

    gpus = []
    if tools["nvidia-smi"]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            gpus = [line.strip() for line in out.splitlines() if line.strip()]
        except Exception:
            gpus = []

    recommended = "docker"
    if tools["sbatch"] and (tools["apptainer"] or tools["singularity"]):
        recommended = "slurm-apptainer"
    elif tools["apptainer"] or tools["singularity"]:
        recommended = "slurm-apptainer"
    elif tools["docker"]:
        recommended = "docker"

    return {
        "tools": tools,
        "gpus": gpus,
        "recommended_runtime": recommended,
    }


def compute_waves(budget_hours: float, wave_hours: float, gpus: int):
    """Split a GPU-hour budget into hard-capped sequential waves."""
    if budget_hours <= 0 or wave_hours <= 0 or gpus <= 0:
        raise ValueError("budget_hours, wave_hours, and gpus must all be positive.")
    total_wall_hours = budget_hours / gpus
    full_waves = int(total_wall_hours // wave_hours)
    remainder = round(total_wall_hours - full_waves * wave_hours, 4)

    waves = []
    for idx in range(full_waves):
        waves.append({"wave": idx + 1, "wall_hours": wave_hours, "gpu_hours": round(wave_hours * gpus, 2)})
    if remainder > 0.01:
        waves.append({"wave": len(waves) + 1, "wall_hours": round(remainder, 2), "gpu_hours": round(remainder * gpus, 2)})
    if not waves:
        waves.append({"wave": 1, "wall_hours": round(total_wall_hours, 2), "gpu_hours": round(budget_hours, 2)})
    return waves


def format_slurm_time(hours: float) -> str:
    total_minutes = int(math.ceil(hours * 60))
    hh = total_minutes // 60
    mm = total_minutes % 60
    return f"{hh:02d}:{mm:02d}:00"


def cmd_list(args):
    if args.json:
        print(json.dumps(CATALOG, indent=2))
        return 0
    print(f"{'ID':<18} {'Status':<16} {'Runtimes':<22} {'Name'}")
    print("-" * 88)
    for item in CATALOG:
        rt = ", ".join(item["runtimes"])
        print(f"{item['id']:<18} {item['status']:<16} {rt:<22} {item['name']}")
        print(f"  Domain:   {item['domain']}")
        print(f"  Hardware: {item['hardware']}")
        print(f"  URL:      {item['url']}")
    return 0


def cmd_plan(args):
    env = detect_environment()
    waves = compute_waves(args.budget_hours, args.wave_hours, args.gpus)
    total_gpu_h = round(sum(w["gpu_hours"] for w in waves), 2)
    report = {
        "budget_hours_requested": args.budget_hours,
        "budget_hours_capped": total_gpu_h,
        "gpus_per_wave": args.gpus,
        "wave_count": len(waves),
        "waves": waves,
        "environment": env,
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("=== Volunteer GPU Donation Plan ===")
    print(f"Budget cap:          {total_gpu_h} GPU-hours ({args.gpus} GPU/wave x {len(waves)} wave(s))")
    for w in waves:
        print(f"  Wave {w['wave']}: {format_slurm_time(w['wall_hours'])} walltime ({w['gpu_hours']} GPU-h)")
    print(f"Recommended runtime: {env['recommended_runtime']}")
    print("Detected tools:      " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in env["tools"].items()))
    if env["gpus"]:
        print("Detected GPUs:       " + "; ".join(env["gpus"]))
    else:
        print("Detected GPUs:       none on this host (normal on a login node or laptop)")
    return 0


def make_executable(path: Path):
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def cmd_init_euroeval(args):
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (out_dir / "cache")

    if args.runtime == "slurm-apptainer":
        waves = compute_waves(args.budget_hours, args.wave_hours, args.gpus)
        partition_line = f"#SBATCH --partition={args.partition}\n" if args.partition else ""
        default_time = format_slurm_time(waves[0]["wall_hours"])

        pull_sh = out_dir / "01_pull_and_auth.sh"
        pull_sh.write_text(
            f"""#!/bin/bash
set -euo pipefail

# Step 1: Pull the EuroEval volunteer worker SIF image (run on login node)
WORK_DIR="{out_dir}"
CACHE_DIR="{cache_dir}"
SIF="${{WORK_DIR}}/euroeval-worker.sif"
mkdir -p "${{WORK_DIR}}/logs" "${{CACHE_DIR}}"

if [ ! -f "$SIF" ]; then
  apptainer pull "$SIF" "docker://{EUROEVAL_IMAGE}"
fi

# Step 2: One-time interactive GitHub App device sign-in (saves state.json into CACHE_DIR)
echo "Starting one-time GitHub App device sign-in..."
echo "Once authenticated and state.json is saved, press Ctrl-C if you are on a login node."
apptainer run --pwd /cache --cleanenv --containall --no-home \\
  -B "${{CACHE_DIR}}:/cache" \\
  -B /tmp:/tmp \\
  "$SIF" \\
  --server {EUROEVAL_BROKER_URL} \\
  --state-dir /cache --once
""",
            encoding="utf-8",
        )
        make_executable(pull_sh)

        health_sh = out_dir / "02_healthcheck.sbatch"
        health_sh.write_text(
            f"""#!/bin/bash
#SBATCH --job-name=euroeval-vol-health
#SBATCH --account={args.account}
{partition_line}#SBATCH --gpus=1
#SBATCH --time=00:10:00
#SBATCH --output={out_dir}/logs/euroeval-vol-health-%j.out
#SBATCH --error={out_dir}/logs/euroeval-vol-health-%j.err

set -euo pipefail

CACHE_DIR="{cache_dir}"
SIF="{out_dir}/euroeval-worker.sif"
mkdir -p "$CACHE_DIR" "{out_dir}/logs"

apptainer exec --nv --pwd /cache --cleanenv --containall --no-home \\
  -B "${{CACHE_DIR}}:/cache" \\
  -B /tmp:/tmp \\
  "$SIF" \\
  python3 -c "import torch, vllm; print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__, 'vllm:', vllm.__version__)"
""",
            encoding="utf-8",
        )
        make_executable(health_sh)

        worker_sh = out_dir / "slurm_euroeval_volunteer_worker.sh"
        worker_sh.write_text(
            f"""#!/bin/bash
#SBATCH --job-name=euroeval-volunteer
#SBATCH --account={args.account}
{partition_line}#SBATCH --gpus={args.gpus}
#SBATCH --time={default_time}
#SBATCH --output={out_dir}/logs/euroeval-volunteer-%j.out
#SBATCH --error={out_dir}/logs/euroeval-volunteer-%j.err

set -euo pipefail

CACHE_DIR="{cache_dir}"
SIF="{out_dir}/euroeval-worker.sif"
mkdir -p "$CACHE_DIR" "{out_dir}/logs"

echo "=== EuroEval Volunteer Worker ==="
echo "Job ID: ${{SLURM_JOB_ID:-local}} | Host: $(hostname) | Start: $(date -Iseconds)"

if [ ! -f "${{CACHE_DIR}}/state.json" ]; then
  echo "ERROR: ${{CACHE_DIR}}/state.json not found. Run ./01_pull_and_auth.sh once interactively first." >&2
  exit 1
fi

apptainer run --nv --pwd /cache --cleanenv --containall --no-home \\
  -B "${{CACHE_DIR}}:/cache" \\
  -B /tmp:/tmp \\
  --env HF_HOME=/cache/hf \\
  --env VLLM_CACHE_ROOT=/cache/vllm \\
  --env EUROEVAL_CACHE_DIR=/cache/euroeval \\
  "$SIF" \\
  --server {EUROEVAL_BROKER_URL} \\
  --state-dir /cache
""",
            encoding="utf-8",
        )
        make_executable(worker_sh)

        submit_lines = [
            "#!/bin/bash",
            "set -euo pipefail",
            f'cd "{out_dir}"',
            f"# Hard-capped donation: {args.budget_hours} GPU-hours across {len(waves)} sequential wave(s)",
            'PREV=""',
        ]
        for w in waves:
            t_str = format_slurm_time(w["wall_hours"])
            if w["wave"] == 1:
                submit_lines.append(
                    f'J{w["wave"]}=$(sbatch --parsable --time={t_str} slurm_euroeval_volunteer_worker.sh)'
                )
            else:
                submit_lines.append(
                    f'J{w["wave"]}=$(sbatch --parsable --time={t_str} --dependency=afterany:${{PREV}} slurm_euroeval_volunteer_worker.sh)'
                )
            submit_lines.append(f'PREV="$J{w["wave"]}"')
            submit_lines.append(
                f'echo "Submitted Wave {w["wave"]}: job=$PREV (walltime={t_str}, {w["gpu_hours"]} GPU-h)"'
            )
        submit_sh = out_dir / "03_submit_waves.sh"
        submit_sh.write_text("\n".join(submit_lines) + "\n", encoding="utf-8")
        make_executable(submit_sh)

        print(f"Generated SLURM + Apptainer EuroEval volunteer bundle in: {out_dir}")
        print(f"  1. {pull_sh.name}  (pull SIF + one-time GitHub App device sign-in)")
        print(f"  2. {health_sh.name}  (quick 1-GPU CUDA/vLLM health check)")
        print(f"  3. {worker_sh.name}  (isolated volunteer worker job)")
        print(f"  4. {submit_sh.name}  (submits {len(waves)} chained wave(s), hard cap {args.budget_hours} GPU-h)")
        return 0

    # Docker runtime
    auth_sh = out_dir / "01_auth_docker.sh"
    auth_sh.write_text(
        f"""#!/bin/bash
set -euo pipefail

CACHE_DIR="{cache_dir}"
mkdir -p "$CACHE_DIR"

docker run --rm -it \\
  -v "${{CACHE_DIR}}:/cache" \\
  {EUROEVAL_IMAGE} \\
  --server {EUROEVAL_BROKER_URL} \\
  --state-dir /cache --once
""",
        encoding="utf-8",
    )
    make_executable(auth_sh)

    run_sh = out_dir / "02_run_docker.sh"
    run_sh.write_text(
        f"""#!/bin/bash
set -euo pipefail

CACHE_DIR="{cache_dir}"
mkdir -p "$CACHE_DIR"

docker run -d --name euroeval-volunteer --gpus all \\
  --restart unless-stopped \\
  -v "${{CACHE_DIR}}:/cache" \\
  -e HF_HOME=/cache/hf \\
  -e VLLM_CACHE_ROOT=/cache/vllm \\
  -e EUROEVAL_CACHE_DIR=/cache/euroeval \\
  {EUROEVAL_IMAGE} \\
  --server {EUROEVAL_BROKER_URL} \\
  --state-dir /cache
""",
        encoding="utf-8",
    )
    make_executable(run_sh)

    print(f"Generated Docker EuroEval volunteer bundle in: {out_dir}")
    print(f"  1. {auth_sh.name}  (one-time interactive GitHub App sign-in)")
    print(f"  2. {run_sh.name}  (start isolated GPU worker container)")
    return 0


def cmd_verify_isolation(args):
    path = Path(args.script)
    if not path.is_file():
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        return 2
    text = path.read_text(encoding="utf-8")

    checks = []

    def add(name, passed, detail):
        checks.append({"check": name, "passed": passed, "detail": detail})

    is_apptainer = "apptainer" in text or "singularity" in text
    is_docker = "docker run" in text

    if is_apptainer:
        add("apptainer_cleanenv", "--cleanenv" in text, "Strips host environment variables (--cleanenv).")
        add("apptainer_containall", "--containall" in text, "Isolates filesystem, IPC, and PID/dev (--containall).")
        add("apptainer_no_home", "--no-home" in text, "Prevents mounting user $HOME (--no-home).")
        add("apptainer_pwd_cache", "--pwd /cache" in text, "Sets working directory inside /cache (--pwd /cache).")
        add("apptainer_gpu_nv", "--nv" in text, "Exposes allocated NVIDIA GPU (--nv).")

    if "#SBATCH" in text:
        add("slurm_time_cap", bool(re.search(r"#SBATCH\s+--time=", text)), "Enforces hard walltime budget cap (#SBATCH --time=).")
        add("slurm_gpu_request", bool(re.search(r"#SBATCH\s+--gpus", text)), "Requests explicit GPU allocation (#SBATCH --gpus).")

    if is_docker:
        add("docker_gpu", "--gpus" in text, "Passes GPU explicitly (--gpus).")
        add("docker_no_privileged", "--privileged" not in text, "Does not run with --privileged.")

    if "euroeval" in text.lower():
        add(
            "euroeval_api_broker",
            EUROEVAL_BROKER_URL in text,
            f"Uses WAF-safe broker URL ({EUROEVAL_BROKER_URL}).",
        )
        add(
            "no_invalid_non_interactive",
            "--non-interactive" not in text,
            "Does not pass unsupported --non-interactive flag.",
        )

    bad_home_bind = bool(re.search(r"(-B|--bind|-v)\s+[\"']?(/home|~/|\$HOME)", text))
    add("no_home_bind_mount", not bad_home_bind, "Does not bind-mount $HOME or /home into the container.")

    all_ok = all(c["passed"] for c in checks)
    if args.json:
        print(json.dumps({"script": str(path), "all_passed": all_ok, "checks": checks}, indent=2))
    else:
        print(f"=== Isolation & Hygiene Audit: {path.name} ===")
        for c in checks:
            mark = "PASS" if c["passed"] else "FAIL"
            print(f"  [{mark}] {c['check']}: {c['detail']}")
        print("Result:", "ALL CHECKS PASSED" if all_ok else "ISSUES FOUND")
    return 0 if all_ok else 1


def build_parser():
    p = argparse.ArgumentParser(description="Volunteer GPU compute helper CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List volunteer GPU initiatives.")
    p_list.add_argument("--json", action="store_true", help="Emit JSON.")
    p_list.set_defaults(func=cmd_list)

    p_plan = sub.add_parser("plan", help="Plan a hard-capped GPU-hour donation wave schedule.")
    p_plan.add_argument("--budget-hours", type=float, default=48.0, help="Total GPU-hours to donate (default: 48).")
    p_plan.add_argument("--wave-hours", type=float, default=24.0, help="Max walltime hours per wave (default: 24).")
    p_plan.add_argument("--gpus", type=int, default=1, help="GPUs per wave (default: 1).")
    p_plan.add_argument("--json", action="store_true", help="Emit JSON.")
    p_plan.set_defaults(func=cmd_plan)

    p_init = sub.add_parser("init-euroeval", help="Generate isolated EuroEval volunteer worker scripts.")
    p_init.add_argument("--runtime", choices=["slurm-apptainer", "docker"], default="slurm-apptainer")
    p_init.add_argument("--out-dir", default="./euroeval-worker", help="Output directory for generated scripts.")
    p_init.add_argument("--cache-dir", default=None, help="Dedicated cache/state directory (default: <out-dir>/cache).")
    p_init.add_argument("--budget-hours", type=float, default=48.0, help="Total GPU-hour budget cap (SLURM only).")
    p_init.add_argument("--wave-hours", type=float, default=24.0, help="Walltime per wave in hours (SLURM only).")
    p_init.add_argument("--gpus", type=int, default=1, help="GPUs per wave (SLURM only).")
    p_init.add_argument("--account", default="YOUR_SLURM_ACCOUNT", help="SLURM project/allocation account.")
    p_init.add_argument("--partition", default="", help="Optional SLURM partition.")
    p_init.set_defaults(func=cmd_init_euroeval)

    p_ver = sub.add_parser("verify-isolation", help="Audit a volunteer worker script for isolation & budget caps.")
    p_ver.add_argument("--script", required=True, help="Path to worker script.")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON.")
    p_ver.set_defaults(func=cmd_verify_isolation)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
