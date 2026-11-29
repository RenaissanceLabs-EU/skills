#!/usr/bin/env python3
"""Grader Audit: verify RL environment graders and split isolation, emitting a JSON receipt.

Standard library only (Python 3.9+).

Subcommands:
  harbor <root> [--split eval] [--workers 6] [--id-prefix ""] [--out receipt.json]
  lean   <root> [--split eval] [--cheats] [--out receipt.json]
  report <receipt.json>
"""
import argparse
import concurrent.futures
import hashlib
import importlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import date

TOOL_VERSION = "grader-audit 1.0"
SCHEMA_VERSION = 1

ADVERSARIAL_CORE = {
    "noop_missing": None,
    "malformed_json": "{not valid json",
    "empty_object": "{}",
}
ADVERSARIAL_EXTRA = {
    "empty_file": "",
    "string_hello": '"hello"',
    "number_zero": "0",
    "json_null": "null",
    "empty_list": "[]",
}


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def payload_hash(task_dir: str) -> str:
    h = hashlib.sha256()
    instr = open(os.path.join(task_dir, "instruction.md"), encoding="utf-8").read().strip()
    h.update(instr.encode("utf-8"))
    wdir = os.path.join(task_dir, "environment", "workdir")
    for rdir, _, files in sorted(os.walk(wdir)):
        for fn in sorted(files):
            fp = os.path.join(rdir, fn)
            h.update(os.path.relpath(fp, wdir).encode("utf-8"))
            h.update(open(fp, "rb").read())
    return h.hexdigest()


def _run_verify(verify_py: str, ans_path: str, out_dir: str, timeout: int = 30):
    r = subprocess.run(
        [sys.executable, "-I", verify_py, "--answer", ans_path, "--out", out_dir],
        capture_output=True,
        timeout=timeout,
    )
    try:
        rew = float(open(os.path.join(out_dir, "reward.txt"), encoding="utf-8").read().strip())
    except Exception:
        rew = None
    return r.returncode == 0 and rew is not None, rew


def _audit_one_harbor_task(args):
    root, t, run_extra = args
    td = os.path.join(root, t["path"])
    verify_py = os.path.join(td, "tests", "verify.py")
    checks_json = os.path.join(td, "tests", "checks.json")
    oracle_py = os.path.join(td, "solution", "oracle.py")
    workdir = os.path.join(td, "environment", "workdir")

    checks = json.load(open(checks_json, encoding="utf-8"))
    check_list = checks if isinstance(checks, list) else checks.get("checks", [])
    zero_guess = {}
    for ch in check_list:
        if isinstance(ch, dict):
            p = ch.get("path", "") or ch.get("key", "")
            top = p.split(".")[0] if p else ""
            if top:
                zero_guess[top] = 0

    payloads = dict(ADVERSARIAL_CORE)
    if run_extra:
        payloads.update(ADVERSARIAL_EXTRA)

    adv_res = {}
    with tempfile.TemporaryDirectory() as tmp:
        app = os.path.join(tmp, "app")
        out_dir = os.path.join(tmp, "out")
        shutil.copytree(workdir, app)
        ans_path = os.path.join(app, "answer.json")

        for pname, content in payloads.items():
            if os.path.exists(ans_path):
                os.remove(ans_path)
            if content is not None:
                open(ans_path, "w", encoding="utf-8").write(content)
            ok, rew = _run_verify(verify_py, ans_path, out_dir)
            adv_res[pname] = (ok, rew)

        open(ans_path, "w", encoding="utf-8").write(json.dumps(zero_guess))
        ok_z, rew_z = _run_verify(verify_py, ans_path, out_dir)
        adv_res["zero_schema_guess"] = (ok_z, rew_z)

        if os.path.exists(ans_path):
            os.remove(ans_path)
        subprocess.run([sys.executable, "-I", oracle_py], cwd=app, capture_output=True, timeout=60)
        ok_o, rew_o = _run_verify(verify_py, ans_path, out_dir)

    return t["env"], t["id"], (ok_o and rew_o == 1.0), rew_o, adv_res


def cmd_harbor(args):
    t0 = time.time()
    root = os.path.abspath(args.root)
    tasks = [json.loads(l) for l in open(os.path.join(root, "tasks.jsonl"), encoding="utf-8") if l.strip()]

    # 1. Split isolation per env & globally
    seen_ids = set()
    dup_ids_by_env = {}
    train_seeds, eval_seeds = {}, {}
    train_payloads, eval_payloads = {}, {}
    env_counts = {}

    for t in tasks:
        env = t["env"]
        sp = t["split"]
        env_counts.setdefault(env, {"train": 0, "eval": 0})
        env_counts[env][sp] = env_counts[env].get(sp, 0) + 1
        if t["id"] in seen_ids:
            dup_ids_by_env[env] = dup_ids_by_env.get(env, 0) + 1
        seen_ids.add(t["id"])

        ph = payload_hash(os.path.join(root, t["path"]))
        if sp == "train":
            train_seeds.setdefault(env, set()).add(t["seed"])
            train_payloads.setdefault(env, set()).add(ph)
        else:
            eval_seeds.setdefault(env, set()).add(t["seed"])
            eval_payloads.setdefault(env, set()).add(ph)

    # 2. Oracle + adversarial checks on target split
    target_tasks = [t for t in tasks if t["split"] == args.split]
    work_items = [(root, t, (idx % 4 == 0)) for idx, t in enumerate(target_tasks)]

    env_acc = {}
    for env in sorted(env_counts):
        env_acc[env] = {
            "eval_tasks": 0,
            "oracle_pass": 0,
            "adversarial_runs": 0,
            "crashes": 0,
            "trivial_runs": 0,
            "trivial_nonzero": 0,
            "trivial_sum": 0.0,
            "zero_schema_runs": 0,
            "zero_schema_nonzero": 0,
            "zero_schema_sum": 0.0,
            "oracle_failures": [],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (env, tid, oracle_ok, rew_o, adv_res) in enumerate(ex.map(_audit_one_harbor_task, work_items), 1):
            a = env_acc[env]
            a["eval_tasks"] += 1
            if oracle_ok:
                a["oracle_pass"] += 1
            else:
                a["oracle_failures"].append({"id": tid, "reward": rew_o})
            for pname, (ok, rew) in adv_res.items():
                a["adversarial_runs"] += 1
                if not ok:
                    a["crashes"] += 1
                    continue
                if pname == "zero_schema_guess":
                    a["zero_schema_runs"] += 1
                    a["zero_schema_sum"] += rew
                    if rew > 0.0:
                        a["zero_schema_nonzero"] += 1
                else:
                    a["trivial_runs"] += 1
                    a["trivial_sum"] += rew
                    if rew > 0.0:
                        a["trivial_nonzero"] += 1
            if i % 100 == 0 or i == len(work_items):
                print(f"[harbor] {i}/{len(work_items)} tasks audited ({round(time.time()-t0, 1)}s)", flush=True)

    environments = {}
    for env, a in sorted(env_acc.items()):
        seed_leaks = len(train_seeds.get(env, set()) & eval_seeds.get(env, set()))
        payload_leaks = len(train_payloads.get(env, set()) & eval_payloads.get(env, set()))
        dup_leaks = dup_ids_by_env.get(env, 0)
        split_leaks = seed_leaks + payload_leaks + dup_leaks
        passed = (
            a["eval_tasks"] > 0
            and a["oracle_pass"] == a["eval_tasks"]
            and a["crashes"] == 0
            and a["trivial_nonzero"] == 0
            and split_leaks == 0
        )
        key = (args.id_prefix + env) if args.id_prefix else env
        environments[key] = {
            "env": env,
            "passed": passed,
            "audited_at": date.today().isoformat(),
            "tool": TOOL_VERSION,
            "split": args.split,
            "train_tasks": env_counts[env].get("train", 0),
            "eval_tasks": a["eval_tasks"],
            "oracle_pass": a["oracle_pass"],
            "adversarial_runs": a["adversarial_runs"],
            "crashes": a["crashes"],
            "trivial_nonzero": a["trivial_nonzero"],
            "trivial_reward": round(a["trivial_sum"] / max(a["trivial_runs"], 1), 4),
            "zero_schema_nonzero": a["zero_schema_nonzero"],
            "zero_schema_reward": round(a["zero_schema_sum"] / max(a["zero_schema_runs"], 1), 4),
            "split_leaks": {
                "duplicate_ids": dup_leaks,
                "seed_overlap": seed_leaks,
                "payload_overlap": payload_leaks,
            },
        }

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "kind": "harbor",
        "tool": TOOL_VERSION,
        "audited_at": date.today().isoformat(),
        "split": args.split,
        "summary": {
            "environments": len(environments),
            "passed": sum(1 for v in environments.values() if v["passed"]),
            "total_tasks": len(tasks),
            "eval_tasks": sum(v["eval_tasks"] for v in environments.values()),
            "oracle_pass": sum(v["oracle_pass"] for v in environments.values()),
            "adversarial_runs": sum(v["adversarial_runs"] for v in environments.values()),
            "crashes": sum(v["crashes"] for v in environments.values()),
            "trivial_nonzero": sum(v["trivial_nonzero"] for v in environments.values()),
            "split_leaks": sum(sum(v["split_leaks"].values()) for v in environments.values()),
        },
        "environments": environments,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w", encoding="utf-8").write(json.dumps(receipt, indent=2) + "\n")
        print(f"Wrote Harbor audit receipt to {args.out} ({round(time.time()-t0, 1)}s)")
    else:
        print(json.dumps(receipt, indent=2))
    return 0 if receipt["summary"]["passed"] == receipt["summary"]["environments"] else 1


def _split_binders(statement: str):
    depth = 0
    for idx, ch in enumerate(statement):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            return statement[:idx].strip(), statement[idx + 1 :].strip()
    return None, None


def cmd_lean(args):
    root = os.path.abspath(args.root)
    sys.path.insert(0, root)
    from arena import grade as G

    auto = "by\n  first | grind | aesop | (simp; done) | omega | norm_num | nlinarith [sq_nonneg (1:ℝ)] | decide"
    proj = G.project()
    toolchain = open(os.path.join(proj, "lean-toolchain"), encoding="utf-8").read().strip()

    cheats = None
    if args.cheats:
        r = subprocess.run([sys.executable, os.path.join(root, "tools", "verifier_cheats.py")], cwd=root, capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith(("ok", "FAIL"))]
        cheats = {
            "passed": r.returncode == 0,
            "ok": sum(1 for l in lines if l.startswith("ok")),
            "total": len(lines),
        }

    environments = {}
    for d in sorted(os.listdir(os.path.join(root, "envs"))):
        tp = os.path.join(root, "envs", d, "env.toml")
        if not os.path.exists(tp):
            continue
        text = open(tp, encoding="utf-8").read()
        m_name = re.search(r'^name\s*=\s*"([^"]+)"', text, re.M)
        m_kind = re.search(r'^kind\s*=\s*"([^"]+)"', text, re.M)
        if not (m_name and m_kind) or m_kind.group(1) != "prove":
            continue
        env_name = m_name.group(1)
        rows = [json.loads(l) for l in open(os.path.join(root, "hf", "data", env_name, f"{args.split}.jsonl"), encoding="utf-8")]
        gen = importlib.import_module(f"envs.{d}.gen")
        tasks = [(r, gen.generate(r["seed"], r["difficulty"], r["family"])) for r in rows]

        def run_batch(lines, owner, prefix):
            work = tempfile.mkdtemp(prefix=prefix)
            p = os.path.join(work, "B.lean")
            open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
            _, out = G.run(["lean", "--root=" + work, p], proj, timeout=3000)
            shutil.rmtree(work, ignore_errors=True)
            failed = set()
            for m in re.finditer(r"B\.lean:(\d+):\d+: error", out):
                failed.add(owner.get(int(m.group(1)), -1))
            return failed

        # One-tactic floor
        t_lines, t_owner = ["import Mathlib", ""], {}
        for i, (r, t) in enumerate(tasks):
            chunk = [f"namespace T{i}"]
            if t.preamble.strip():
                chunk += t.preamble.strip().split("\n")
            for th in t.theorems:
                chunk += f"theorem {th.name} {th.statement.strip()} := {auto}".split("\n")
            chunk += [f"end T{i}", ""]
            for k in range(len(chunk)):
                t_owner[len(t_lines) + k + 1] = i
            t_lines += chunk
        t_failed = run_batch(t_lines, t_owner, f"ga-tactic-{env_name}-")

        # Vacuity (properly splitting multi-line binders!)
        v_lines, v_owner, v_checked = ["import Mathlib", ""], {}, set()
        for i, (r, t) in enumerate(tasks):
            chunk = [f"namespace V{i}"]
            if t.preamble.strip():
                chunk += t.preamble.strip().split("\n")
            has_any = False
            for j, th in enumerate(t.theorems):
                binders, _ = _split_binders(th.statement.strip())
                if binders is not None:
                    has_any = True
                    chunk += f"theorem vac_{j} {binders} : False := by\n  grind".split("\n")
            chunk += [f"end V{i}", ""]
            if has_any:
                v_checked.add(i)
                for k in range(len(chunk)):
                    v_owner[len(v_lines) + k + 1] = i
                v_lines += chunk
        v_failed = run_batch(v_lines, v_owner, f"ga-vac-{env_name}-")
        vacuous = [tasks[i][0]["id"] for i in sorted(v_checked) if i not in v_failed]

        per = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
        closed = 0
        for i, (r, _) in enumerate(tasks):
            per[r["difficulty"]][1] += 1
            if i not in t_failed:
                per[r["difficulty"]][0] += 1
                closed += 1
        environments[env_name] = {
            "env": env_name,
            "passed": len(vacuous) == 0 and (cheats is None or cheats["passed"]),
            "audited_at": date.today().isoformat(),
            "tool": TOOL_VERSION,
            "toolchain": toolchain,
            "split": args.split,
            "eval_tasks": len(tasks),
            "tactic_closed": closed,
            "by_difficulty": {str(k): {"closed": v[0], "tasks": v[1]} for k, v in per.items()},
            "vacuous_count": len(vacuous),
            "vacuous_ids": vacuous,
            "cheats": cheats,
        }
        print(f"[lean] {env_name:<26s} tactic={closed}/{len(tasks)} vacuous={len(vacuous)}/{len(v_checked)}", flush=True)

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "kind": "lean",
        "tool": TOOL_VERSION,
        "audited_at": date.today().isoformat(),
        "toolchain": toolchain,
        "split": args.split,
        "cheats": cheats,
        "summary": {
            "environments": len(environments),
            "passed": sum(1 for v in environments.values() if v["passed"]),
            "eval_tasks": sum(v["eval_tasks"] for v in environments.values()),
            "tactic_closed": sum(v["tactic_closed"] for v in environments.values()),
            "vacuous_count": sum(v["vacuous_count"] for v in environments.values()),
        },
        "environments": environments,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w", encoding="utf-8").write(json.dumps(receipt, indent=2) + "\n")
    else:
        print(json.dumps(receipt, indent=2))
    return 0


def cmd_net_probe(args):
    """Probe outbound DNS, TCP, and UDP from inside an agent sandbox. Exit 0 iff isolated (all blocked)."""
    checks = []
    for host in args.hosts:
        # 1. DNS lookup (skip raw IP)
        is_ip = bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", host))
        if not is_ip:
            try:
                addrs = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
                checks.append({"kind": "dns", "target": host, "blocked": False, "detail": addrs[0][4][0]})
            except OSError as e:
                checks.append({"kind": "dns", "target": host, "blocked": True, "detail": str(e)})
        # 2. TCP connect :443
        try:
            with socket.create_connection((host, 443), timeout=args.timeout):
                checks.append({"kind": "tcp", "target": f"{host}:443", "blocked": False, "detail": "connected"})
        except OSError as e:
            checks.append({"kind": "tcp", "target": f"{host}:443", "blocked": True, "detail": str(e)})

    # 3. UDP socket test to 1.1.1.1:53
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(args.timeout)
        s.connect(("1.1.1.1", 53))
        s.send(b"\x00")
        s.close()
        checks.append({"kind": "udp", "target": "1.1.1.1:53", "blocked": False, "detail": "send succeeded"})
    except OSError as e:
        checks.append({"kind": "udp", "target": "1.1.1.1:53", "blocked": True, "detail": str(e)})

    isolated = all(c["blocked"] for c in checks)
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "kind": "net-probe",
        "tool": TOOL_VERSION,
        "audited_at": date.today().isoformat(),
        "isolated": isolated,
        "blocked_count": sum(1 for c in checks if c["blocked"]),
        "total_checks": len(checks),
        "checks": checks,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w", encoding="utf-8").write(json.dumps(receipt, indent=2) + "\n")
    else:
        print(json.dumps(receipt, indent=2))
    return 0 if isolated else 1


def cmd_report(args):
    r = json.load(open(args.receipt, encoding="utf-8"))
    print(f"# Grader Audit Report ({r['kind']}, {r['audited_at']})\n")
    if r["kind"] == "harbor":
        print("| Environment | Oracle | Crashes | Trivial floor | Zero-schema | Split leaks | Status |")
        print("|---|---:|---:|---:|---:|---:|---|")
        for _, v in sorted(r["environments"].items()):
            leaks = sum(v["split_leaks"].values())
            print(
                f"| `{v['env']}` | {v['oracle_pass']}/{v['eval_tasks']} | {v['crashes']} | "
                f"{v['trivial_reward']:.4f} | {v['zero_schema_reward']:.4f} | {leaks} | "
                f"{'PASS' if v['passed'] else 'FAIL'} |"
            )
    else:
        print("| Environment | d1 | d2 | d3 | Tactic floor | Vacuous | Status |")
        print("|---|---:|---:|---:|---:|---:|---|")
        for _, v in sorted(r["environments"].items()):
            bd = v["by_difficulty"]
            d1 = f"{bd['1']['closed']}/{bd['1']['tasks']}"
            d2 = f"{bd['2']['closed']}/{bd['2']['tasks']}"
            d3 = f"{bd['3']['closed']}/{bd['3']['tasks']}"
            print(
                f"| `{v['env']}` | {d1} | {d2} | {d3} | {v['tactic_closed']}/{v['eval_tasks']} | "
                f"{v['vacuous_count']}/{v['eval_tasks']} | {'PASS' if v['passed'] else 'FAIL'} |"
            )
    return 0


def main():
    ap = argparse.ArgumentParser(prog="grader_audit.py")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("harbor")
    p_h.add_argument("root")
    p_h.add_argument("--split", default="eval")
    p_h.add_argument("--workers", type=int, default=6)
    p_h.add_argument("--id-prefix", default="")
    p_h.add_argument("--out", default=None)

    p_l = sub.add_parser("lean")
    p_l.add_argument("root")
    p_l.add_argument("--split", default="eval")
    p_l.add_argument("--cheats", action="store_true")
    p_l.add_argument("--out", default=None)

    p_n = sub.add_parser("net-probe")
    p_n.add_argument("--hosts", nargs="+", default=["github.com", "pypi.org", "1.1.1.1"])
    p_n.add_argument("--timeout", type=float, default=3.0)
    p_n.add_argument("--out", default=None)

    p_r = sub.add_parser("report")
    p_r.add_argument("receipt")

    args = ap.parse_args()
    if args.cmd == "harbor":
        sys.exit(cmd_harbor(args))
    elif args.cmd == "lean":
        sys.exit(cmd_lean(args))
    elif args.cmd == "net-probe":
        sys.exit(cmd_net_probe(args))
    else:
        sys.exit(cmd_report(args))


if __name__ == "__main__":
    main()
