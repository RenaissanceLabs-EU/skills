#!/usr/bin/env python3
"""metabench — Lean, deterministic runner and native result-file reader for lm-eval and EuroEval.

Python 3.9+ standard library only. Owns three things:
  1. A plain JSON list of benchmarks (suites/*.json)
  2. A runner that invokes `lm_eval` and `euroeval` on a Hugging Face model ID
  3. A reader that builds one table directly from their own result files, with harness versions beside it

No home-made YAML parser. No log regexes. No weights, thresholds, or fake aggregates.
Failed benchmarks are never hidden: they appear as FAILED in the table and `run` exits non-zero.

Usage:
  python3 scripts/metabench.py <hf_model> <suite.json> [--out-dir runs/m1] [--dry-run] [--limit 100]
  python3 scripts/metabench.py table <run_dir> [--format markdown|json]
  python3 scripts/metabench.py compare <run_dir_a> <run_dir_b>
  python3 scripts/metabench.py list-suites
"""
import argparse
import datetime
import glob
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITES_DIR = os.path.join(SKILL_DIR, "suites")


def load_suite(path):
    """Load a plain JSON suite file (or YAML only if PyYAML is installed)."""
    resolved = path
    if not os.path.exists(resolved):
        for cand in (os.path.join(SUITES_DIR, path), os.path.join(SUITES_DIR, path + ".json")):
            if os.path.exists(cand):
                resolved = cand
                break
    with open(resolved, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    if resolved.endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore
            data = yaml.safe_load(text)
        except ImportError:
            raise RuntimeError("YAML suites require PyYAML (`pip install pyyaml`), or use plain JSON (.json).")
    else:
        data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("benchmarks"), list) or not data["benchmarks"]:
        raise ValueError(f"Suite must be a JSON object with a non-empty 'benchmarks' list: {resolved}")
    return resolved, sha, data


def detect_version(pkg_names, cli_bin):
    """Detect installed harness version via package metadata or CLI --version."""
    for pkg in pkg_names:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        proc = subprocess.run([cli_bin, "--version"], capture_output=True, text=True, timeout=5)
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        if proc.returncode == 0 and out:
            return out[0].strip()
    except Exception:
        pass
    return "unknown"


def build_command(entry, model, out_dir, seed=42, limit=None):
    """Build exact native argv for `lm_eval` or `euroeval`."""
    harness = entry.get("harness")
    if harness == "lm_eval":
        task = entry["task"]
        cmd = [
            "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={model}",
            "--tasks", task,
            "--seed", str(seed),
            "--output_path", out_dir,
        ]
        if entry.get("num_fewshot") is not None:
            cmd += ["--num_fewshot", str(entry["num_fewshot"])]
        if limit is not None:
            cmd += ["--limit", str(limit)]
        if entry.get("confirm_run_unsafe_code"):
            cmd.append("--confirm_run_unsafe_code")
        return cmd

    if harness == "euroeval":
        cmd = ["euroeval", "--model", model]
        if entry.get("language"):
            cmd += ["--language", str(entry["language"])]
        if entry.get("task"):
            cmd += ["--task", str(entry["task"])]
        if entry.get("dataset"):
            cmd += ["--dataset", str(entry["dataset"])]
        if entry.get("num_iterations") is not None:
            cmd += ["--num-iterations", str(entry["num_iterations"])]
        return cmd

    raise ValueError(f"Unsupported harness '{harness}'. Supported harnesses: lm_eval, euroeval.")


def entry_slug(entry, idx):
    h = entry["harness"]
    detail = entry.get("task") or entry.get("dataset") or entry.get("language") or str(idx)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(detail))
    return f"{idx:02d}_{h}_{safe}"


# ---------------------------------------------------------------------------
# Native Result-File Readers (zero regexes)
# ---------------------------------------------------------------------------

def read_lm_eval_dir(bench_dir, fallback_version="unknown"):
    """Read lm-eval's own results_*.json files directly."""
    rows = []
    files = sorted(glob.glob(os.path.join(bench_dir, "**", "results_*.json"), recursive=True))
    # Also accept results.json if written directly
    direct = os.path.join(bench_dir, "results.json")
    if os.path.exists(direct) and direct not in files:
        files.append(direct)

    for fpath in files:
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        ver = str(data.get("lm_eval_version") or data.get("config", {}).get("lm_eval_version") or fallback_version)
        results = data.get("results") or {}
        for task_name, metrics in sorted(results.items()):
            if not isinstance(metrics, dict):
                continue
            for m_key, val in sorted(metrics.items()):
                if m_key == "alias" or "stderr" in m_key or not isinstance(val, (int, float)):
                    continue
                # Match corresponding stderr key if present (e.g. acc,none -> acc_stderr,none)
                parts = m_key.split(",", 1)
                se_key = f"{parts[0]}_stderr,{parts[1]}" if len(parts) == 2 else f"{m_key}_stderr"
                se_val = metrics.get(se_key)
                rows.append({
                    "harness": "lm_eval",
                    "harness_version": ver,
                    "task": task_name,
                    "metric": m_key,
                    "score": float(val),
                    "se": float(se_val) if isinstance(se_val, (int, float)) else None,
                    "status": "ok",
                    "result_file": fpath,
                })
    return rows


def read_euroeval_dir(bench_dir, fallback_version="unknown"):
    """Read EuroEval's own euroeval_benchmark_results.jsonl directly."""
    rows = []
    files = sorted(glob.glob(os.path.join(bench_dir, "**", "*euroeval*results*.jsonl"), recursive=True))
    for fpath in files:
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                ver = str(rec.get("euroeval_version") or fallback_version)
                dataset = rec.get("dataset") or rec.get("task") or "unknown"
                langs = rec.get("dataset_languages") or []
                lang_tag = f" ({','.join(langs)})" if langs else ""
                res = rec.get("results") or {}
                total = res.get("total") if isinstance(res, dict) else {}
                if not isinstance(total, dict):
                    continue
                for m_key, val in sorted(total.items()):
                    if m_key.endswith("_se") or not isinstance(val, (int, float)):
                        continue
                    se_val = total.get(f"{m_key}_se")
                    rows.append({
                        "harness": "euroeval",
                        "harness_version": ver,
                        "task": f"{dataset}{lang_tag}",
                        "metric": m_key,
                        "score": float(val),
                        "se": float(se_val) if isinstance(se_val, (int, float)) else None,
                        "status": "ok",
                        "result_file": fpath,
                    })
    return rows


def collect_run_table(run_dir):
    """Build one unified table from a run directory's manifest + native harness result files."""
    meta_path = os.path.join(run_dir, "run.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    versions = meta.get("harness_versions") or {}
    rows = []

    if meta.get("entries"):
        for ent in meta["entries"]:
            b_dir = ent["dir"]
            h = ent["harness"]
            h_ver = versions.get(h, "unknown")
            if ent.get("exit_code") != 0:
                rows.append({
                    "harness": h,
                    "harness_version": h_ver,
                    "task": ent.get("label", ent["slug"]),
                    "metric": "—",
                    "score": None,
                    "se": None,
                    "status": f"FAILED (exit={ent.get('exit_code')})",
                    "result_file": os.path.join(b_dir, "stderr.log"),
                })
                continue
            parsed = read_lm_eval_dir(b_dir, h_ver) if h == "lm_eval" else read_euroeval_dir(b_dir, h_ver)
            if not parsed:
                rows.append({
                    "harness": h,
                    "harness_version": h_ver,
                    "task": ent.get("label", ent["slug"]),
                    "metric": "—",
                    "score": None,
                    "se": None,
                    "status": "FAILED (no result file)",
                    "result_file": b_dir,
                })
            else:
                rows.extend(parsed)
    else:
        # Standalone directory scan mode (works even on hand-run harness folders)
        rows.extend(read_lm_eval_dir(run_dir))
        rows.extend(read_euroeval_dir(run_dir))

    return {
        "model": meta.get("model", os.path.basename(os.path.abspath(run_dir))),
        "suite_name": meta.get("suite_name", "—"),
        "suite_sha256": meta.get("suite_sha256", ""),
        "seed": meta.get("seed"),
        "timestamp_utc": meta.get("timestamp_utc", ""),
        "harness_versions": versions,
        "any_failed": any(r["status"] != "ok" for r in rows),
        "rows": rows,
    }


def format_table_markdown(table):
    lines = [
        f"# metabench Results · `{table['model']}`",
        "",
        f"- **Suite:** `{table['suite_name']}`" + (f" (`sha256:{table['suite_sha256'][:12]}`)" if table.get("suite_sha256") else "") + (f" · **Seed:** `{table['seed']}`" if table.get("seed") is not None else ""),
    ]
    if table.get("harness_versions"):
        v_str = " · ".join(f"`{k}=={v}`" for k, v in sorted(table["harness_versions"].items()))
        lines.append(f"- **Harnesses:** {v_str}")
    lines += [
        "",
        "| Task | Metric | Score | ± SE | Harness | Version | Status |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for r in table["rows"]:
        sc = f"{r['score']:.4f}" if r["score"] is not None else "—"
        se = f"{r['se']:.4f}" if r["se"] is not None else "—"
        lines.append(f"| `{r['task']}` | `{r['metric']}` | {sc} | {se} | `{r['harness']}` | `{r['harness_version']}` | `{r['status']}` |")
    return "\n".join(lines) + "\n"


def format_compare_markdown(dir_a, dir_b):
    ta = collect_run_table(dir_a)
    tb = collect_run_table(dir_b)
    ma = {(r["harness"], r["task"], r["metric"]): r for r in ta["rows"]}
    mb = {(r["harness"], r["task"], r["metric"]): r for r in tb["rows"]}
    keys = list(dict.fromkeys(list(ma.keys()) + list(mb.keys())))
    lines = [
        f"# metabench Compare: `{ta['model']}` → `{tb['model']}`",
        "",
        "| Task | Metric | Harness | Baseline | Candidate | Δ |",
        "|---|---|---|---:|---:|---:|",
    ]
    for k in keys:
        ra, rb = ma.get(k), mb.get(k)
        sa = ra["score"] if ra and ra["score"] is not None else None
        sb = rb["score"] if rb and rb["score"] is not None else None
        delta = f"{(sb - sa):+.4f}" if (sa is not None and sb is not None) else "—"
        va = f"{sa:.4f}" if sa is not None else (ra["status"] if ra else "—")
        vb = f"{sb:.4f}" if sb is not None else (rb["status"] if rb else "—")
        lines.append(f"| `{k[1]}` | `{k[2]}` | `{k[0]}` | {va} | {vb} | {delta} |")
    return "\n".join(lines) + "\n"


def run_suite(model, suite_path, out_dir=None, seed_override=None, limit=None, dry_run=False):
    resolved, sha, suite = load_suite(suite_path)
    seed = seed_override if seed_override is not None else int(suite.get("seed", 42))
    benches = suite["benchmarks"]
    run_dir = out_dir or os.path.join(os.getcwd(), "metabench_runs", f"{datetime.date.today().isoformat()}_{sha[:8]}")

    versions = {
        "lm_eval": detect_version(["lm_eval", "lm-eval"], "lm_eval"),
        "euroeval": detect_version(["euroeval"], "euroeval"),
    }

    if dry_run:
        plan = []
        for idx, b in enumerate(benches, 1):
            slug = entry_slug(b, idx)
            b_dir = os.path.join(run_dir, slug)
            cmd = build_command(b, model, b_dir, seed=seed, limit=limit)
            plan.append({"slug": slug, "harness": b["harness"], "version": versions.get(b["harness"], "unknown"), "command": cmd})
        return {"dry_run": True, "model": model, "suite_name": suite.get("name", os.path.basename(resolved)), "suite_sha256": sha, "seed": seed, "plan": plan}, 0

    os.makedirs(run_dir, exist_ok=True)
    entries_meta = []
    any_failed = False

    for idx, b in enumerate(benches, 1):
        slug = entry_slug(b, idx)
        b_dir = os.path.join(run_dir, slug)
        os.makedirs(b_dir, exist_ok=True)
        cmd = build_command(b, model, b_dir, seed=seed, limit=limit)
        label = b.get("task") or b.get("dataset") or f"lang={b.get('language', '')}"
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = str(seed)

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=b_dir if b["harness"] == "euroeval" else None,
                capture_output=True,
                text=True,
                env=env,
            )
            rc = proc.returncode
            with open(os.path.join(b_dir, "stdout.log"), "w", encoding="utf-8") as f:
                f.write(proc.stdout)
            with open(os.path.join(b_dir, "stderr.log"), "w", encoding="utf-8") as f:
                f.write(proc.stderr)
        except FileNotFoundError as exc:
            rc = 127
            with open(os.path.join(b_dir, "stderr.log"), "w", encoding="utf-8") as f:
                f.write(f"Executable not found: {exc}\n")

        if rc != 0:
            any_failed = True
        entries_meta.append({
            "slug": slug,
            "harness": b["harness"],
            "label": label,
            "dir": b_dir,
            "command": cmd,
            "exit_code": rc,
            "duration_s": round(time.monotonic() - t0, 3),
        })

    meta = {
        "model": model,
        "suite_name": suite.get("name", os.path.basename(resolved)),
        "suite_path": resolved,
        "suite_sha256": sha,
        "seed": seed,
        "timestamp_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "harness_versions": versions,
        "entries": entries_meta,
    }
    with open(os.path.join(run_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    table = collect_run_table(run_dir)
    if table["any_failed"]:
        any_failed = True
    return table, (1 if any_failed else 0)


def main():
    argv = sys.argv[1:]
    if argv and argv[0] not in ("run", "table", "compare", "list-suites", "-h", "--help"):
        argv = ["run"] + argv

    ap = argparse.ArgumentParser(prog="metabench", description="Lean runner & native result-file reader for lm-eval and EuroEval.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a suite of lm-eval / EuroEval benchmarks on a Hugging Face model ID")
    p_run.add_argument("model", help="Hugging Face model ID or local HF checkpoint path")
    p_run.add_argument("suite", help="Path to suite JSON file (or bundled suite name)")
    p_run.add_argument("--out-dir", help="Output directory for native harness result files and run.json")
    p_run.add_argument("--seed", type=int, default=None, help="Override deterministic seed")
    p_run.add_argument("--limit", type=int, default=None, help="Optional --limit passed to lm_eval for smoke tests")
    p_run.add_argument("--dry-run", action="store_true", help="Print exact native harness commands without executing")
    p_run.add_argument("--format", choices=["markdown", "json"], default="markdown")

    p_tbl = sub.add_parser("table", help="Build one table from native lm-eval / EuroEval result files in a run directory")
    p_tbl.add_argument("run_dir")
    p_tbl.add_argument("--format", choices=["markdown", "json"], default="markdown")

    p_cmp = sub.add_parser("compare", help="Compare two run directories side-by-side")
    p_cmp.add_argument("run_dir_a")
    p_cmp.add_argument("run_dir_b")

    sub.add_parser("list-suites", help="List bundled JSON suites")

    args = ap.parse_args(argv)

    if args.cmd == "list-suites":
        for fname in sorted(os.listdir(SUITES_DIR)):
            if fname.endswith(".json"):
                _, sha, data = load_suite(os.path.join(SUITES_DIR, fname))
                print(f"{fname:34s}  benchmarks={len(data['benchmarks']):2d}  sha256={sha[:10]}  {data.get('name', '')}")
        return

    if args.cmd == "table":
        tbl = collect_run_table(args.run_dir)
        print(json.dumps(tbl, indent=2, ensure_ascii=False) if args.format == "json" else format_table_markdown(tbl))
        sys.exit(1 if tbl["any_failed"] else 0)

    if args.cmd == "compare":
        print(format_compare_markdown(args.run_dir_a, args.run_dir_b))
        return

    if args.cmd == "run":
        res, exit_code = run_suite(
            args.model, args.suite, out_dir=args.out_dir,
            seed_override=args.seed, limit=args.limit, dry_run=args.dry_run,
        )
        if args.dry_run:
            if args.format == "json":
                print(json.dumps(res, indent=2, ensure_ascii=False))
            else:
                print(f"# metabench Dry Run · `{res['model']}` · `{res['suite_name']}` (seed={res['seed']})\n")
                for p in res["plan"]:
                    print(f"- `{p['harness']}=={p['version']}`: `{' '.join(p['command'])}`")
            return
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.format == "json" else format_table_markdown(res))
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
