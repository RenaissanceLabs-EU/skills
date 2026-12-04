#!/usr/bin/env python3
"""metabench — Deterministic, YAML-driven evaluation suite runner (Python 3.9+ stdlib only).

Usage:
  # Direct shorthand
  python3 scripts/metabench.py <artifact> <suite.yaml> [--dry-run] [--out receipt.json]

  # Explicit subcommands
  python3 scripts/metabench.py run <artifact> <suite.yaml> [--dry-run] [--only swedish,math] [--limit 100] [--out receipt.json]
  python3 scripts/metabench.py validate <suite.yaml>
  python3 scripts/metabench.py compare <baseline.json> <candidate.json>
  python3 scripts/metabench.py list-suites
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

SCHEMA_VERSION = 1
SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITES_DIR = os.path.join(SKILL_DIR, "suites")


# ---------------------------------------------------------------------------
# Minimal deterministic YAML loader (uses PyYAML if installed, else built-in)
# ---------------------------------------------------------------------------

def _parse_scalar(val):
    s = val.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(x) for x in inner.split(",")]
    return s


def _strip_comment(line):
    in_s = False
    in_d = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            if i == 0 or line[i - 1].isspace():
                return line[:i]
    return line


def load_yaml_stdlib(text):
    """Parse clean 2-level YAML (top-level scalars, nested dicts, and list-of-dicts)."""
    lines = []
    for raw in text.splitlines():
        cleaned = _strip_comment(raw).rstrip()
        if cleaned.strip():
            indent = len(cleaned) - len(cleaned.lstrip(" "))
            lines.append((indent, cleaned.strip()))

    root = {}
    i = 0
    while i < len(lines):
        indent, content = lines[i]
        if indent == 0 and ":" in content:
            k, v = content.split(":", 1)
            k = k.strip()
            v = v.strip()
            if v:
                root[k] = _parse_scalar(v)
                i += 1
            else:
                i += 1
                if i < len(lines) and lines[i][0] > 0 and lines[i][1].startswith("- "):
                    arr = []
                    list_indent = lines[i][0]
                    while i < len(lines) and lines[i][0] >= list_indent:
                        ind, c = lines[i]
                        if ind == list_indent and c.startswith("- "):
                            item_str = c[2:].strip()
                            if ":" in item_str:
                                ik, iv = item_str.split(":", 1)
                                obj = {ik.strip(): _parse_scalar(iv)}
                                i += 1
                                while i < len(lines) and lines[i][0] > list_indent:
                                    sub_ind, sub_c = lines[i]
                                    if ":" in sub_c:
                                        sk, sv = sub_c.split(":", 1)
                                        obj[sk.strip()] = _parse_scalar(sv)
                                    i += 1
                                arr.append(obj)
                            else:
                                arr.append(_parse_scalar(item_str))
                                i += 1
                        else:
                            break
                    root[k] = arr
                else:
                    obj = {}
                    while i < len(lines) and lines[i][0] > 0:
                        _, sub_c = lines[i]
                        if ":" in sub_c:
                            sk, sv = sub_c.split(":", 1)
                            obj[sk.strip()] = _parse_scalar(sv)
                        i += 1
                    root[k] = obj
        else:
            i += 1
    return root


def load_suite(path):
    resolved = path
    if not os.path.exists(resolved):
        candidate = os.path.join(SUITES_DIR, path)
        if os.path.exists(candidate):
            resolved = candidate
        elif os.path.exists(candidate + ".yaml"):
            resolved = candidate + ".yaml"
    with open(resolved, "rb") as f:
        raw_bytes = f.read()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
    except Exception:
        data = load_yaml_stdlib(text)
    if not isinstance(data, dict) or not isinstance(data.get("benchmarks"), list):
        raise ValueError(f"Invalid suite YAML (missing 'benchmarks' list): {resolved}")
    return resolved, sha, data


# ---------------------------------------------------------------------------
# Metric extraction & validation
# ---------------------------------------------------------------------------

def extract_json_path(obj, path_expr):
    cur = obj
    for part in str(path_expr).split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


def extract_metric(bench, stdout, stderr, out_dir):
    # 1. Explicit JSON file + json path
    json_file = bench.get("metric_json_file")
    json_path = bench.get("metric_json_path")
    if json_file and json_path:
        fpath = os.path.join(out_dir, json_file) if not os.path.isabs(json_file) else json_file
        if os.path.exists(fpath):
            try:
                val = extract_json_path(json.load(open(fpath, encoding="utf-8")), json_path)
                if val is not None:
                    return val
            except Exception:
                pass

    # 2. Try parsing stdout as JSON if json_path is set
    if json_path:
        for line in reversed(stdout.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    val = extract_json_path(json.loads(s), json_path)
                    if val is not None:
                        return val
                except Exception:
                    pass

    # 3. Regex on stdout + stderr
    pattern = bench.get("metric_regex")
    if pattern:
        m = re.search(pattern, stdout + "\n" + stderr)
        if m:
            try:
                return float(m.group(1))
            except (IndexError, ValueError):
                pass
    return None


def validate_suite(path):
    resolved, sha, suite = load_suite(path)
    errors = []
    warnings = []
    benches = suite.get("benchmarks") or []
    if not benches:
        errors.append("Suite has zero benchmarks.")
    seen_ids = set()
    for idx, b in enumerate(benches):
        bid = b.get("id")
        if not bid:
            errors.append(f"Benchmark #{idx+1} missing 'id'.")
        elif bid in seen_ids:
            errors.append(f"Duplicate benchmark id: '{bid}'.")
        seen_ids.add(bid)
        cmd = b.get("command")
        if not cmd:
            errors.append(f"Benchmark '{bid}' missing 'command'.")
        else:
            first_bin = shlex.split(str(cmd))[0] if str(cmd).strip() else ""
            if first_bin and not first_bin.startswith("{") and shutil.which(first_bin) is None:
                warnings.append(f"Benchmark '{bid}': binary '{first_bin}' not found on PATH.")
    return {
        "suite_path": resolved,
        "suite_sha256": sha,
        "name": suite.get("name", os.path.basename(resolved)),
        "benchmark_count": len(benches),
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Suite Execution
# ---------------------------------------------------------------------------

def render_command(template, ctx):
    cmd = str(template)
    for k, v in ctx.items():
        cmd = cmd.replace("{" + k + "}", str(v))
    return cmd


def run_suite(artifact, suite_path, dry_run=False, only=None, limit=None, seed_override=None, out_path=None, run_dir=None, resume=False):
    resolved, sha, suite = load_suite(suite_path)
    defaults = suite.get("defaults") or {}
    seed = seed_override if seed_override is not None else int(suite.get("seed", defaults.get("seed", 42)))
    eff_limit = limit if limit is not None else defaults.get("limit", "")
    timeout_s = int(defaults.get("timeout_s", 1800))

    only_set = {x.strip().lower() for x in (only or "").split(",") if x.strip()}
    benches = suite.get("benchmarks") or []
    selected = []
    for b in benches:
        if only_set:
            bid = str(b.get("id", "")).lower()
            cap = str(b.get("capability", "")).lower()
            if bid not in only_set and cap not in only_set:
                continue
        selected.append(b)

    work_dir = run_dir or os.path.join(os.getcwd(), "metabench_runs", f"{datetime.date.today().isoformat()}_{sha[:8]}")
    if not dry_run:
        os.makedirs(work_dir, exist_ok=True)

    prior_results = {}
    if resume and out_path and os.path.exists(out_path):
        try:
            prev = json.load(open(out_path, encoding="utf-8"))
            for r in prev.get("results") or []:
                if r.get("status") == "ok":
                    prior_results[r["id"]] = r
        except Exception:
            pass

    results = []
    for b in selected:
        bid = b["id"]
        b_dir = os.path.join(work_dir, bid)
        ctx = {
            "artifact": artifact,
            "seed": seed,
            "limit": eff_limit,
            "out_dir": b_dir,
            "temperature": defaults.get("temperature", 0),
        }
        cmd_str = render_command(b["command"], ctx)
        weight = float(b.get("weight", 1.0))
        threshold = b.get("pass_threshold")

        if bid in prior_results:
            results.append(prior_results[bid])
            continue

        if dry_run:
            results.append({
                "id": bid,
                "capability": b.get("capability", "general"),
                "runner": b.get("runner", "shell"),
                "weight": weight,
                "metric": b.get("metric", "score"),
                "command": cmd_str,
                "status": "dry_run",
                "score": None,
                "pass_threshold": threshold,
                "passed_threshold": None,
                "duration_s": 0.0,
            })
            continue

        os.makedirs(b_dir, exist_ok=True)
        env = os.environ.copy()
        env["METABENCH_SEED"] = str(seed)
        env["PYTHONHASHSEED"] = str(seed)
        env["METABENCH_ARTIFACT"] = str(artifact)

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd_str,
                shell=True,
                capture_output=True,
                text=True,
                timeout=int(b.get("timeout_s", timeout_s)),
                env=env,
            )
            dur = round(time.monotonic() - t0, 3)
            with open(os.path.join(b_dir, "stdout.log"), "w", encoding="utf-8") as f:
                f.write(proc.stdout)
            with open(os.path.join(b_dir, "stderr.log"), "w", encoding="utf-8") as f:
                f.write(proc.stderr)
            val = extract_metric(b, proc.stdout, proc.stderr, b_dir) if proc.returncode == 0 else None
            passed = (val >= float(threshold)) if (val is not None and threshold is not None) else None
            results.append({
                "id": bid,
                "capability": b.get("capability", "general"),
                "runner": b.get("runner", "shell"),
                "weight": weight,
                "metric": b.get("metric", "score"),
                "command": cmd_str,
                "status": "ok" if (proc.returncode == 0 and val is not None) else ("no_metric" if proc.returncode == 0 else "failed"),
                "exit_code": proc.returncode,
                "score": val,
                "pass_threshold": threshold,
                "passed_threshold": passed,
                "duration_s": dur,
            })
        except subprocess.TimeoutExpired:
            results.append({
                "id": bid,
                "capability": b.get("capability", "general"),
                "runner": b.get("runner", "shell"),
                "weight": weight,
                "metric": b.get("metric", "score"),
                "command": cmd_str,
                "status": "timeout",
                "exit_code": -1,
                "score": None,
                "pass_threshold": threshold,
                "passed_threshold": False if threshold is not None else None,
                "duration_s": round(time.monotonic() - t0, 3),
            })

    # Compute weighted aggregate score across succeeded benchmarks
    scored = [r for r in results if r["score"] is not None]
    w_sum = sum(r["weight"] for r in scored)
    agg = round(sum(r["score"] * r["weight"] for r in scored) / w_sum, 4) if w_sum > 0 else None

    # Per-capability breakdown
    cap_scores = {}
    for r in scored:
        c = r["capability"]
        cap_scores.setdefault(c, []).append((r["score"], r["weight"]))
    by_cap = {
        c: round(sum(s * w for s, w in vals) / sum(w for _, w in vals), 4)
        for c, vals in cap_scores.items()
    }

    gate_checks = [r["passed_threshold"] for r in results if r["passed_threshold"] is not None]
    all_passed = all(gate_checks) if gate_checks else None

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "tool": "metabench",
        "artifact": artifact,
        "suite_name": suite.get("name", os.path.basename(resolved)),
        "suite_path": resolved,
        "suite_sha256": sha,
        "seed": seed,
        "dry_run": dry_run,
        "timestamp_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "aggregate_score": agg,
        "by_capability": by_cap,
        "all_thresholds_passed": all_passed,
        "results": results,
    }
    if out_path and not dry_run:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2, ensure_ascii=False)
    return receipt


def format_run_markdown(rec):
    lines = [
        f"# metabench Receipt · `{rec['artifact']}`",
        "",
        f"- **Suite:** `{rec['suite_name']}` (`sha256:{rec['suite_sha256'][:12]}`) · **Seed:** `{rec['seed']}` · **Mode:** `{'dry-run' if rec['dry_run'] else 'executed'}`",
        f"- **Aggregate Score:** `{rec['aggregate_score']}` · **All Thresholds Passed:** `{rec['all_thresholds_passed']}`",
        "",
        "| Benchmark | Capability | Status | Metric | Score | Threshold | Time |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for r in rec["results"]:
        sc = f"{r['score']:.4f}" if r["score"] is not None else "—"
        th = f"{r['pass_threshold']}" if r["pass_threshold"] is not None else "—"
        if r["passed_threshold"] is True:
            th += " ✓"
        elif r["passed_threshold"] is False:
            th += " ✗"
        lines.append(f"| `{r['id']}` | {r['capability']} | `{r['status']}` | `{r['metric']}` | {sc} | {th} | {r['duration_s']}s |")
    if rec["dry_run"]:
        lines += ["", "## Resolved Commands (Dry Run)", ""]
        for r in rec["results"]:
            lines.append(f"- **`{r['id']}`**: `{r['command']}`")
    return "\n".join(lines) + "\n"


def compare_receipts(path_a, path_b):
    a = json.load(open(path_a, encoding="utf-8"))
    b = json.load(open(path_b, encoding="utf-8"))
    map_a = {r["id"]: r for r in a.get("results", [])}
    map_b = {r["id"]: r for r in b.get("results", [])}
    all_ids = list(dict.fromkeys(list(map_a.keys()) + list(map_b.keys())))
    lines = [
        f"# metabench Compare: `{a['artifact']}` → `{b['artifact']}`",
        "",
        f"- **Suite A:** `{a['suite_name']}` (`{a['suite_sha256'][:10]}`) · **Suite B:** `{b['suite_name']}` (`{b['suite_sha256'][:10]}`)",
        "",
        "| Benchmark | Baseline | Candidate | Δ |",
        "|---|---:|---:|---:|",
    ]
    for bid in all_ids:
        sa = map_a.get(bid, {}).get("score")
        sb = map_b.get(bid, {}).get("score")
        delta = f"{(sb - sa):+.4f}" if (sa is not None and sb is not None) else "—"
        lines.append(f"| `{bid}` | {f'{sa:.4f}' if sa is not None else '—'} | {f'{sb:.4f}' if sb is not None else '—'} | {delta} |")
    aa, ab = a.get("aggregate_score"), b.get("aggregate_score")
    agg_d = f"{(ab - aa):+.4f}" if (aa is not None and ab is not None) else "—"
    lines.append(f"| **Aggregate** | **{f'{aa:.4f}' if aa is not None else '—'}** | **{f'{ab:.4f}' if ab is not None else '—'}** | **{agg_d}** |")
    return "\n".join(lines) + "\n"


def main():
    # Support direct shorthand: metabench <artifact> <suite.yaml> [flags...]
    argv = sys.argv[1:]
    if argv and argv[0] not in ("run", "validate", "compare", "list-suites", "-h", "--help"):
        argv = ["run"] + argv

    ap = argparse.ArgumentParser(prog="metabench", description="Deterministic YAML-driven evaluation runner.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a YAML benchmark suite against an artifact (model, checkpoint, or endpoint)")
    p_run.add_argument("artifact", help="Model ID, local checkpoint path, or API model name")
    p_run.add_argument("suite", help="Path to suite YAML (or built-in suite name)")
    p_run.add_argument("--dry-run", action="store_true", help="Print resolved deterministic commands without executing")
    p_run.add_argument("--only", default="", help="Comma-separated benchmark IDs or capabilities to run")
    p_run.add_argument("--limit", type=int, default=None, help="Override sample limit per benchmark")
    p_run.add_argument("--seed", type=int, default=None, help="Override deterministic RNG seed")
    p_run.add_argument("--out", help="Write JSON receipt to path")
    p_run.add_argument("--run-dir", help="Directory for per-benchmark logs and outputs")
    p_run.add_argument("--resume", action="store_true", help="Skip benchmarks already succeeded in --out")
    p_run.add_argument("--format", choices=["markdown", "json"], default="markdown")

    p_val = sub.add_parser("validate", help="Validate a YAML suite and check required CLI binaries")
    p_val.add_argument("suite")

    p_cmp = sub.add_parser("compare", help="Compare two metabench JSON receipts")
    p_cmp.add_argument("baseline")
    p_cmp.add_argument("candidate")

    sub.add_parser("list-suites", help="List bundled YAML evaluation suites")

    args = ap.parse_args(argv)

    if args.cmd == "list-suites":
        for fname in sorted(os.listdir(SUITES_DIR)):
            if fname.endswith(".yaml") or fname.endswith(".yml"):
                _, sha, data = load_suite(os.path.join(SUITES_DIR, fname))
                print(f"{fname:34s}  benchmarks={len(data.get('benchmarks', [])):2d}  sha256={sha[:10]}  {data.get('name', '')}")
        return

    if args.cmd == "validate":
        res = validate_suite(args.suite)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["valid"] else 1)

    if args.cmd == "compare":
        print(compare_receipts(args.baseline, args.candidate))
        return

    if args.cmd == "run":
        rec = run_suite(
            args.artifact,
            args.suite,
            dry_run=args.dry_run,
            only=args.only,
            limit=args.limit,
            seed_override=args.seed,
            out_path=args.out,
            run_dir=args.run_dir,
            resume=args.resume,
        )
        if args.format == "json":
            print(json.dumps(rec, indent=2, ensure_ascii=False))
        else:
            print(format_run_markdown(rec))


if __name__ == "__main__":
    main()
