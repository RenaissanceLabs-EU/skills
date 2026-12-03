#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy"]
# ///
"""Analyze weight-delta (LoRA) subspace convergence across independent adapters of a base model.

Uses exact low-rank QR + small-SVD algebra on (B, A) factors without materializing full
d_out x d_in weight matrices, and reads .safetensors directly with NumPy (no PyTorch needed).

Subcommands:
  cohort   Discover independent LoRA adapters for a base model from local hfmodels.db
  fetch    Download only adapter_config.json + adapter_model.safetensors into local cache
  analyze  Compute layer localization, effective rank, Frobenius cosine, and Grassmann
           subspace overlap (with random-baseline enrichment and optional group contrast)
  report   Render a Markdown summary from a receipt JSON
"""
import argparse
import collections
import datetime
import json
import math
import os
import re
import sqlite3
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

SCHEMA_VERSION = 1
DEFAULT_CACHE = os.path.expanduser("~/.cache/lora-subspace")


def _require_numpy():
    try:
        import numpy as np
        return np
    except ImportError:
        sys.stderr.write(
            "Error: 'numpy' is required for `analyze`. Run with:\n"
            "  uv run -q scripts/lora_subspace.py analyze ...\n"
            "or install numpy in your Python environment.\n"
        )
        sys.exit(2)


# ---------------------------------------------------------------------------
# Pure-NumPy .safetensors reader (F32, F16, BF16, F64)
# ---------------------------------------------------------------------------

def load_safetensors(path: str):
    """Read a .safetensors file into {name: np.ndarray(float32)} without torch/safetensors."""
    np = _require_numpy()
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        raw = f.read()

    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        buf = memoryview(raw)[start:end]
        if dtype == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(shape)
        elif dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape).copy()
        elif dtype == "F64":
            arr = np.frombuffer(buf, dtype=np.float64).astype(np.float32).reshape(shape)
        else:
            continue
        tensors[name] = arr
    return tensors


# ---------------------------------------------------------------------------
# LoRA Key Parsing & Exact Low-Rank SVD
# ---------------------------------------------------------------------------

RE_LAYER = re.compile(r"(?:layers|h|blocks)\.(\d+)\.")
RE_LORA_SUFFIX = re.compile(r"\.lora_([AB])(?:\.[^.]+)?\.weight$")


def parse_lora_pairs(tensors: dict, config: dict):
    """Group lora_A and lora_B tensors by canonical module name.

    Returns dict[module_key] -> {"A": (r, d_in), "B": (d_out, r), "scale": float, "layer": int|None, "proj": str}
    """
    alpha = float(config.get("lora_alpha", config.get("r", 16) or 16))
    r_cfg = float(config.get("r", 16) or 16)
    use_rslora = bool(config.get("use_rslora", False))

    grouped = collections.defaultdict(dict)
    for k, arr in tensors.items():
        m = RE_LORA_SUFFIX.search(k)
        if not m:
            continue
        ab = m.group(1)
        base_key = k[: m.start()]
        # Strip common PEFT wrapper prefixes so adapters with slightly different wrappers align
        base_key = re.sub(r"^(?:base_model\.model\.|model\.)", "", base_key)
        grouped[base_key][ab] = arr

    pairs = {}
    for mod, d in grouped.items():
        if "A" not in d or "B" not in d:
            continue
        A = d["A"]
        B = d["B"]
        if A.ndim != 2 or B.ndim != 2:
            continue
        # Ensure B is (d_out, r) and A is (r, d_in)
        if B.shape[1] != A.shape[0]:
            if B.shape[0] == A.shape[1]:
                B = B.T
                A = A.T
            else:
                continue
        r = B.shape[1]
        if r == 0:
            continue
        denom = math.sqrt(r) if use_rslora else float(r)
        scale = alpha / denom if denom > 0 else 1.0
        lm = RE_LAYER.search(mod)
        layer = int(lm.group(1)) if lm else None
        proj = mod.split(".")[-1]
        pairs[mod] = {
            "A": A,
            "B": B,
            "scale": scale,
            "r": r,
            "d_out": B.shape[0],
            "d_in": A.shape[1],
            "layer": layer,
            "proj": proj,
        }
    return pairs


def low_rank_svd(B, A, scale: float):
    """Exact thin SVD of scale * (B @ A) in O((d_out + d_in) * r^2) without forming B @ A."""
    np = _require_numpy()
    B64 = np.asarray(B, dtype=np.float64)
    A64 = np.asarray(A, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        Qb, Rb = np.linalg.qr(B64, mode="reduced")
        Qa, Ra = np.linalg.qr(A64.T, mode="reduced")
        M = (scale * Rb) @ Ra.T
        Ut, S, Vt = np.linalg.svd(M, full_matrices=False)
        U = (Qb @ Ut).astype(np.float32)        # (d_out, r)
        V = (Qa @ Vt.T).astype(np.float32)      # (d_in, r)
        S = S.astype(np.float32)
    # Keep non-trivial singular values
    mask = S > 1e-12
    return U[:, mask], S[mask], V[:, mask]


def spectral_stats(S):
    """Compute Frobenius norm, spectral norm, effective rank (Roy-Vetterli), and stable rank."""
    np = _require_numpy()
    if S.size == 0:
        return {"frob": 0.0, "spectral": 0.0, "erank": 0.0, "stable_rank": 0.0, "top1_energy": 0.0}
    s2 = S * S
    frob2 = float(np.sum(s2))
    frob = math.sqrt(max(0.0, frob2))
    spec = float(S[0])
    stable_rank = frob2 / (spec * spec) if spec > 0 else 0.0
    p = S / float(np.sum(S))
    p = p[p > 1e-15]
    ent = -float(np.sum(p * np.log(p)))
    erank = math.exp(ent)
    top1 = float(s2[0] / frob2) if frob2 > 0 else 0.0
    return {
        "frob": frob,
        "spectral": spec,
        "erank": erank,
        "stable_rank": stable_rank,
        "top1_energy": top1,
    }


def compare_low_rank_modules(m1: dict, m2: dict, top_k: int = 8):
    """Compare two low-rank SVD representations of the same module.

    Returns:
      frob_cos: exact Frobenius cosine similarity <dW1, dW2> / (||dW1|| ||dW2||)
      out_overlap: mean cos^2(theta) of top-k left (output) singular vectors
      out_enrichment: out_overlap / random_baseline (k / d_out)
      in_overlap: mean cos^2(theta) of top-k right (input) singular vectors
      in_enrichment: in_overlap / random_baseline (k / d_in)
    """
    np = _require_numpy()
    U1, S1, V1 = m1["U"], m1["S"], m1["V"]
    U2, S2, V2 = m2["U"], m2["S"], m2["V"]
    if S1.size == 0 or S2.size == 0:
        return None
    if U1.shape[0] != U2.shape[0] or V1.shape[0] != V2.shape[0]:
        return None

    # Exact Frobenius inner product: tr((U1^T U2) diag(S2) (V2^T V1) diag(S1))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        UtU = U1.astype(np.float64).T @ U2.astype(np.float64)  # (r1, r2)
        VtV = V1.astype(np.float64).T @ V2.astype(np.float64)  # (r1, r2)
    inner = float(np.sum((S1[:, None] * UtU) * (VtV * S2[None, :])))
    denom = m1["stats"]["frob"] * m2["stats"]["frob"]
    frob_cos = inner / denom if denom > 0 else 0.0

    # Grassmann subspace overlap (mean squared cosine of principal angles)
    k_eff = min(top_k, U1.shape[1], U2.shape[1])
    if k_eff <= 0:
        return None
    UtU_k = UtU[:k_eff, :k_eff]
    VtV_k = VtV[:k_eff, :k_eff]
    out_overlap = float(np.sum(UtU_k * UtU_k)) / k_eff
    in_overlap = float(np.sum(VtV_k * VtV_k)) / k_eff

    # Expected overlap of two independent random k-subspaces in R^d is k / d
    out_rand = k_eff / float(U1.shape[0])
    in_rand = k_eff / float(V1.shape[0])
    return {
        "frob_cos": frob_cos,
        "abs_frob_cos": abs(frob_cos),
        "out_overlap": out_overlap,
        "out_enrichment": out_overlap / out_rand if out_rand > 0 else 0.0,
        "in_overlap": in_overlap,
        "in_enrichment": in_overlap / in_rand if in_rand > 0 else 0.0,
        "k_eff": k_eff,
    }


# ---------------------------------------------------------------------------
# Cohort Discovery via local hfmodels.db
# ---------------------------------------------------------------------------

def find_hfmodels_db(explicit_path: str = None) -> str:
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    if os.environ.get("HFMODELS_DB"):
        candidates.append(os.environ["HFMODELS_DB"])
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))
    candidates.extend([
        os.path.join(repo_root, "hf-model-search", "hfmodels.db"),
        os.path.join(os.path.dirname(repo_root), "hfmodels", "hfmodels.db"),
        os.path.join(os.getcwd(), "hfmodels", "hfmodels.db"),
        os.path.expanduser("~/.cache/hfmodels/hfmodels.db"),
    ])
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "Could not locate hfmodels.db. Pull it via `hf-model-search` (`python3 scripts/hfmodels.py pull`) "
        "or pass --db /path/to/hfmodels.db."
    )


def cmd_cohort(args):
    db_path = find_hfmodels_db(args.db)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row

    sql = [
        "SELECT m.id, m.author, m.downloads, m.downloads_all, m.likes, m.created_at, m.library, m.license",
        "FROM models m",
        "WHERE m.base_model = ? AND m.base_relation = 'adapter' AND (m.gated IS NULL OR m.gated IN ('no', '0', 0)) AND (m.disabled IS NULL OR m.disabled = 0)",
    ]
    params = [args.base_model]

    if not args.all_libraries:
        sql.append("AND m.library = 'peft'")
    if args.min_downloads > 0:
        sql.append("AND m.downloads_all >= ?")
        params.append(args.min_downloads)
    if args.query:
        for term in args.query.lower().split():
            sql.append("AND (LOWER(m.id) LIKE ? OR EXISTS (SELECT 1 FROM tags t WHERE t.rid = m.rid AND LOWER(t.value) LIKE ?))")
            like = f"%{term}%"
            params.extend([like, like])
    if args.lang:
        sql.append("AND EXISTS (SELECT 1 FROM tags t WHERE t.rid = m.rid AND t.kind = 'language' AND t.value = ?)")
        params.append(args.lang)

    sql.append("ORDER BY m.downloads_all DESC, m.likes DESC LIMIT ?")
    params.append(args.limit * 5 if args.dedup_authors else args.limit)

    rows = [dict(r) for r in con.execute(" ".join(sql), params).fetchall()]
    con.close()

    if args.dedup_authors:
        seen_authors = set()
        filtered = []
        for r in rows:
            if r["author"] in seen_authors:
                continue
            seen_authors.add(r["author"])
            filtered.append(r)
            if len(filtered) >= args.limit:
                break
        rows = filtered

    out_obj = {
        "base_model": args.base_model,
        "query": args.query,
        "dedup_authors": args.dedup_authors,
        "count": len(rows),
        "adapters": rows,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
            f.write("\n")

    if args.format == "json":
        print(json.dumps(out_obj, indent=2))
    elif args.format == "ids":
        for r in rows:
            print(r["id"])
    else:
        print(f"Cohort for {args.base_model} ({len(rows)} adapters, dedup_authors={args.dedup_authors}):")
        for r in rows:
            print(f"  {r['id']:<55s}  dl_all={r['downloads_all']:>7d}  likes={r['likes']:>4d}  lib={r['library'] or '-'}")
    return 0


# ---------------------------------------------------------------------------
# Fetching Adapter Files from Hugging Face Hub
# ---------------------------------------------------------------------------

def _hf_headers():
    h = {"User-Agent": "renaissance-labs-lora-subspace/1.0"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def _download_file(url: str, dest: str, max_bytes: int):
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        cl = resp.headers.get("Content-Length")
        if cl and int(cl) > max_bytes:
            raise ValueError(f"File exceeds --max-mb limit ({int(cl) / 1e6:.1f} MB > {max_bytes / 1e6:.1f} MB)")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        total = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 17)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    f.close()
                    os.remove(tmp)
                    raise ValueError(f"File exceeded --max-mb limit during download")
                f.write(chunk)
        os.replace(tmp, dest)
        return total


def fetch_adapter(repo_id: str, cache_dir: str, max_mb: float = 150.0):
    safe_dir = os.path.join(cache_dir, repo_id.replace("/", "__"))
    cfg_path = os.path.join(safe_dir, "adapter_config.json")
    st_path = os.path.join(safe_dir, "adapter_model.safetensors")

    if os.path.isfile(cfg_path) and os.path.isfile(st_path):
        return {"id": repo_id, "dir": safe_dir, "status": "cached"}

    base_url = f"https://huggingface.co/{urllib.parse.quote(repo_id, safe='/')}/resolve/main"
    try:
        _download_file(f"{base_url}/adapter_config.json", cfg_path, max_bytes=2 * 1024 * 1024)
        size = _download_file(f"{base_url}/adapter_model.safetensors", st_path, max_bytes=int(max_mb * 1024 * 1024))
        return {"id": repo_id, "dir": safe_dir, "status": "downloaded", "bytes": size}
    except Exception as ex:
        return {"id": repo_id, "dir": safe_dir, "status": "skipped", "reason": str(ex)}


def cmd_fetch(args):
    ids = list(args.adapters or [])
    if args.cohort:
        data = json.load(open(args.cohort, encoding="utf-8"))
        for a in data.get("adapters", []):
            ids.append(a["id"] if isinstance(a, dict) else str(a))
    if not ids:
        sys.stderr.write("No adapter IDs supplied (pass positional IDs or --cohort cohort.json).\n")
        return 1

    results = []
    for repo_id in ids:
        res = fetch_adapter(repo_id, args.cache_dir, max_mb=args.max_mb)
        results.append(res)
        print(f"  [{res['status']:<10s}] {repo_id}" + (f" ({res.get('reason')})" if res["status"] == "skipped" else ""))

    ok = [r for r in results if r["status"] in ("cached", "downloaded")]
    print(f"Ready: {len(ok)}/{len(results)} adapters in {args.cache_dir}")
    return 0


# ---------------------------------------------------------------------------
# Subspace & Spectral Analysis
# ---------------------------------------------------------------------------

def discover_adapter_dirs(paths, group_map: dict):
    found = []
    for p in paths:
        if os.path.isfile(os.path.join(p, "adapter_model.safetensors")):
            name = os.path.basename(os.path.abspath(p)).replace("__", "/")
            found.append((name, os.path.abspath(p), group_map.get(name, "default")))
        elif os.path.isdir(p):
            for entry in sorted(os.listdir(p)):
                sub = os.path.join(p, entry)
                if os.path.isfile(os.path.join(sub, "adapter_model.safetensors")):
                    name = entry.replace("__", "/")
                    found.append((name, os.path.abspath(sub), group_map.get(name, group_map.get(entry, "default"))))
    return found


def analyze_adapters(adapter_specs, top_k: int = 8, min_frob: float = 0.0):
    """Run full low-rank SVD, localization, and pairwise subspace convergence analysis."""
    np = _require_numpy()
    loaded = []
    skipped = []

    for name, adir, group in adapter_specs:
        cfg_p = os.path.join(adir, "adapter_config.json")
        st_p = os.path.join(adir, "adapter_model.safetensors")
        cfg = json.load(open(cfg_p, encoding="utf-8")) if os.path.isfile(cfg_p) else {}
        tensors = load_safetensors(st_p)
        pairs = parse_lora_pairs(tensors, cfg)
        if not pairs:
            continue

        mods = {}
        layer_energy = collections.Counter()
        proj_energy = collections.Counter()
        eranks = []
        sranks = []
        top1s = []
        total_frob2 = 0.0

        for mod_key, p in pairs.items():
            U, S, V = low_rank_svd(p["B"], p["A"], p["scale"])
            st = spectral_stats(S)
            mods[mod_key] = {
                "U": U,
                "S": S,
                "V": V,
                "stats": st,
                "layer": p["layer"],
                "proj": p["proj"],
                "r": p["r"],
            }
            e2 = st["frob"] ** 2
            total_frob2 += e2
            if p["layer"] is not None:
                layer_energy[p["layer"]] += e2
            proj_energy[p["proj"]] += e2
            if st["erank"] > 0:
                eranks.append(st["erank"])
                sranks.append(st["stable_rank"])
                top1s.append(st["top1_energy"])

        total_frob = math.sqrt(total_frob2)
        if min_frob > 0.0 and total_frob < min_frob:
            skipped.append({"id": name, "group": group, "total_frob_norm": round(total_frob, 4), "reason": f"below --min-frob {min_frob}"})
            continue

        # Normalize layer/proj energy shares
        layer_share = {str(k): round(v / total_frob2, 4) for k, v in sorted(layer_energy.items())} if total_frob2 > 0 else {}
        proj_share = {k: round(v / total_frob2, 4) for k, v in proj_energy.most_common()} if total_frob2 > 0 else {}

        loaded.append({
            "id": name,
            "group": group,
            "base_model": cfg.get("base_model_name_or_path"),
            "rank_config": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "module_count": len(mods),
            "total_frob_norm": round(math.sqrt(total_frob2), 4),
            "mean_effective_rank": round(float(np.mean(eranks)), 3) if eranks else 0.0,
            "mean_stable_rank": round(float(np.mean(sranks)), 3) if sranks else 0.0,
            "mean_top1_energy": round(float(np.mean(top1s)), 4) if top1s else 0.0,
            "layer_energy_share": layer_share,
            "proj_energy_share": proj_share,
            "_mods": mods,
            "_layer_vec": layer_energy,
        })

    if not loaded:
        raise RuntimeError("No valid LoRA adapters with lora_A / lora_B safetensors pairs were loaded.")

    # Aggregate cohort layer & projection localization
    agg_layer = collections.defaultdict(list)
    agg_proj = collections.defaultdict(list)
    for a in loaded:
        for l, s in a["layer_energy_share"].items():
            agg_layer[int(l)].append(s)
        for p, s in a["proj_energy_share"].items():
            agg_proj[p].append(s)

    cohort_layer_profile = [
        {"layer": l, "mean_energy_share": round(float(np.mean(vals)), 4), "adapters": len(vals)}
        for l, vals in sorted(agg_layer.items())
    ]
    cohort_proj_profile = [
        {"proj": p, "mean_energy_share": round(float(np.mean(vals)), 4), "adapters": len(vals)}
        for p, vals in sorted(agg_proj.items(), key=lambda kv: -float(np.mean(kv[1])))
    ]

    # Pairwise comparisons
    pair_summaries = []
    mod_convergence = collections.defaultdict(lambda: {"out_enr": [], "in_enr": [], "abs_cos": []})
    layer_profile_corrs = []

    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            a1, a2 = loaded[i], loaded[j]
            shared = sorted(set(a1["_mods"].keys()) & set(a2["_mods"].keys()))
            if not shared:
                continue

            fcos, afcos, out_ov, out_enr, in_ov, in_enr = [], [], [], [], [], []
            for mk in shared:
                cmp = compare_low_rank_modules(a1["_mods"][mk], a2["_mods"][mk], top_k=top_k)
                if cmp is None:
                    continue
                fcos.append(cmp["frob_cos"])
                afcos.append(cmp["abs_frob_cos"])
                out_ov.append(cmp["out_overlap"])
                out_enr.append(cmp["out_enrichment"])
                in_ov.append(cmp["in_overlap"])
                in_enr.append(cmp["in_enrichment"])
                mod_convergence[mk]["out_enr"].append(cmp["out_enrichment"])
                mod_convergence[mk]["in_enr"].append(cmp["in_enrichment"])
                mod_convergence[mk]["abs_cos"].append(cmp["abs_frob_cos"])

            if not fcos:
                continue

            # Layer-energy profile cosine between the two adapters
            all_layers = sorted(set(a1["_layer_vec"].keys()) | set(a2["_layer_vec"].keys()))
            l_cos = None
            if len(all_layers) >= 2:
                v1 = np.array([a1["_layer_vec"].get(l, 0.0) for l in all_layers], dtype=np.float64)
                v2 = np.array([a2["_layer_vec"].get(l, 0.0) for l in all_layers], dtype=np.float64)
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 > 0 and n2 > 0:
                    l_cos = float(np.dot(v1, v2) / (n1 * n2))
                    layer_profile_corrs.append(l_cos)

            same_group = (a1["group"] == a2["group"])
            pair_summaries.append({
                "adapter_a": a1["id"],
                "adapter_b": a2["id"],
                "group_a": a1["group"],
                "group_b": a2["group"],
                "same_group": same_group,
                "shared_modules": len(fcos),
                "mean_frob_cos": round(float(np.mean(fcos)), 4),
                "mean_abs_frob_cos": round(float(np.mean(afcos)), 4),
                "mean_out_overlap": round(float(np.mean(out_ov)), 4),
                "mean_out_enrichment": round(float(np.mean(out_enr)), 2),
                "mean_in_overlap": round(float(np.mean(in_ov)), 4),
                "mean_in_enrichment": round(float(np.mean(in_enr)), 2),
                "layer_profile_cos": round(l_cos, 4) if l_cos is not None else None,
            })

    pair_summaries.sort(key=lambda x: x["mean_out_enrichment"], reverse=True)

    # Top converging modules across the cohort
    top_modules = []
    for mk, d in mod_convergence.items():
        if not d["out_enr"]:
            continue
        top_modules.append({
            "module": mk,
            "pairs": len(d["out_enr"]),
            "mean_out_enrichment": round(float(np.mean(d["out_enr"])), 2),
            "mean_in_enrichment": round(float(np.mean(d["in_enr"])), 2),
            "mean_abs_frob_cos": round(float(np.mean(d["abs_cos"])), 4),
        })
    top_modules.sort(key=lambda x: x["mean_out_enrichment"], reverse=True)

    # Group contrast (within-group vs between-group convergence)
    groups = sorted({a["group"] for a in loaded})
    group_contrast = None
    if len(groups) >= 2 and pair_summaries:
        within = [p for p in pair_summaries if p["same_group"]]
        between = [p for p in pair_summaries if not p["same_group"]]
        if within and between:
            group_contrast = {
                "groups": groups,
                "within_pairs": len(within),
                "between_pairs": len(between),
                "within_mean_out_enrichment": round(float(np.mean([p["mean_out_enrichment"] for p in within])), 2),
                "between_mean_out_enrichment": round(float(np.mean([p["mean_out_enrichment"] for p in between])), 2),
                "within_mean_abs_frob_cos": round(float(np.mean([p["mean_abs_frob_cos"] for p in within])), 4),
                "between_mean_abs_frob_cos": round(float(np.mean([p["mean_abs_frob_cos"] for p in between])), 4),
            }

    cohort_summary = {
        "adapters_analyzed": len(loaded),
        "pairs_compared": len(pair_summaries),
        "mean_effective_rank": round(float(np.mean([a["mean_effective_rank"] for a in loaded])), 3),
        "mean_abs_frob_cos": round(float(np.mean([p["mean_abs_frob_cos"] for p in pair_summaries])), 4) if pair_summaries else None,
        "mean_out_enrichment": round(float(np.mean([p["mean_out_enrichment"] for p in pair_summaries])), 2) if pair_summaries else None,
        "mean_in_enrichment": round(float(np.mean([p["mean_in_enrichment"] for p in pair_summaries])), 2) if pair_summaries else None,
        "mean_layer_profile_cos": round(float(np.mean(layer_profile_corrs)), 4) if layer_profile_corrs else None,
    }

    # Strip private arrays before serializing
    adapters_out = [{k: v for k, v in a.items() if not k.startswith("_")} for a in loaded]

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "top_k": top_k,
        "cohort_summary": cohort_summary,
        "group_contrast": group_contrast,
        "layer_localization": cohort_layer_profile,
        "projection_localization": cohort_proj_profile,
        "top_converging_modules": top_modules[:15],
        "pairs": pair_summaries,
        "adapters": adapters_out,
        "skipped_adapters": skipped,
    }


def render_markdown(rec: dict) -> str:
    cs = rec["cohort_summary"]
    lines = [
        "# LoRA Subspace Convergence Receipt",
        "",
        f"- **Adapters analyzed:** {cs['adapters_analyzed']} ({cs['pairs_compared']} pairs, top-{rec['top_k']} subspaces)",
        f"- **Mean effective rank:** `{cs['mean_effective_rank']}`",
        f"- **Mean |Frobenius cosine|:** `{cs['mean_abs_frob_cos']}`",
        f"- **Mean output-subspace enrichment vs. random:** `{cs['mean_out_enrichment']}x`",
        f"- **Mean input-subspace enrichment vs. random:** `{cs['mean_in_enrichment']}x`",
        f"- **Mean layer-profile cosine:** `{cs['mean_layer_profile_cos']}`",
    ]
    gc = rec.get("group_contrast")
    if gc:
        lines += [
            "",
            "## Within-Group vs. Between-Group Contrast",
            "",
            f"- **Groups:** {', '.join(gc['groups'])}",
            f"- **Within-group output enrichment:** `{gc['within_mean_out_enrichment']}x` (|Frob cos| `{gc['within_mean_abs_frob_cos']}`, {gc['within_pairs']} pairs)",
            f"- **Between-group output enrichment:** `{gc['between_mean_out_enrichment']}x` (|Frob cos| `{gc['between_mean_abs_frob_cos']}`, {gc['between_pairs']} pairs)",
        ]

    if rec.get("projection_localization"):
        lines += ["", "## Projection Energy Localization", "", "| Projection | Mean Energy Share | Adapters |", "|---|---:|---:|"]
        for p in rec["projection_localization"]:
            lines.append(f"| `{p['proj']}` | {p['mean_energy_share']:.1%} | {p['adapters']} |")

    if rec.get("top_converging_modules"):
        lines += ["", "## Top Converging Modules (Output Subspace vs. Random)", "", "| Module | Output Enrichment | Input Enrichment | |Frob Cos| |", "|---|---:|---:|---:|"]
        for m in rec["top_converging_modules"][:10]:
            lines.append(f"| `{m['module']}` | {m['mean_out_enrichment']:.2f}x | {m['mean_in_enrichment']:.2f}x | {m['mean_abs_frob_cos']:.4f} |")

    return "\n".join(lines) + "\n"


def cmd_analyze(args):
    group_map = {}
    for spec in args.group or []:
        if "=" in spec:
            gname, path_or_id = spec.split("=", 1)
            if os.path.isdir(path_or_id):
                for entry in os.listdir(path_or_id):
                    group_map[entry] = gname
                    group_map[entry.replace("__", "/")] = gname
                group_map[os.path.basename(os.path.abspath(path_or_id)).replace("__", "/")] = gname
            else:
                group_map[path_or_id] = gname

    specs = discover_adapter_dirs(args.paths, group_map)
    if not specs:
        sys.stderr.write("No adapter directories containing adapter_model.safetensors found.\n")
        return 1

    rec = analyze_adapters(specs, top_k=args.top_k, min_frob=args.min_frob)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
            f.write("\n")

    if args.format == "json":
        print(json.dumps(rec, indent=2))
    else:
        print(render_markdown(rec))
    return 0


def cmd_report(args):
    rec = json.load(open(args.receipt, encoding="utf-8"))
    print(render_markdown(rec))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyze LoRA weight-delta subspace convergence across adapters.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_coh = sub.add_parser("cohort", help="Find independent LoRA adapters for a base model via hfmodels.db.")
    p_coh.add_argument("--base-model", required=True, help="Exact base model ID (e.g. Qwen/Qwen3-8B).")
    p_coh.add_argument("--query", default=None, help="Optional domain keywords (e.g. 'math', 'code', 'medical').")
    p_coh.add_argument("--lang", default=None, help="Optional two-letter language tag (e.g. 'sv').")
    p_coh.add_argument("--min-downloads", type=int, default=0, help="Minimum lifetime downloads.")
    p_coh.add_argument("--dedup-authors", action="store_true", help="Keep at most one adapter per author/org.")
    p_coh.add_argument("--all-libraries", action="store_true", help="Include non-PEFT adapters (default: library='peft' only).")
    p_coh.add_argument("--limit", type=int, default=20, help="Max adapters to return (default: 20).")
    p_coh.add_argument("--db", default=None, help="Path to hfmodels.db (auto-detected if omitted).")
    p_coh.add_argument("--out", default=None, help="Write cohort JSON to this path.")
    p_coh.add_argument("--format", choices=["table", "json", "ids"], default="table")
    p_coh.set_defaults(func=cmd_cohort)

    p_f = sub.add_parser("fetch", help="Download adapter_config.json + adapter_model.safetensors to cache.")
    p_f.add_argument("adapters", nargs="*", help="Adapter repo IDs (owner/name).")
    p_f.add_argument("--cohort", default=None, help="Cohort JSON produced by `cohort --out`.")
    p_f.add_argument("--cache-dir", default=DEFAULT_CACHE, help=f"Cache directory (default: {DEFAULT_CACHE}).")
    p_f.add_argument("--max-mb", type=float, default=150.0, help="Skip adapters larger than this MB (default: 150).")
    p_f.set_defaults(func=cmd_fetch)

    p_a = sub.add_parser("analyze", help="Analyze LoRA spectral profiles and pairwise subspace convergence.")
    p_a.add_argument("paths", nargs="+", help="One or more adapter directories or parent directories containing adapters.")
    p_a.add_argument("--top-k", type=int, default=8, help="Top-k singular vectors for Grassmann subspace overlap (default: 8).")
    p_a.add_argument("--min-frob", type=float, default=0.0, help="Skip near-zero/untrained adapters with total Frobenius norm below this value.")
    p_a.add_argument("--group", action="append", help="Optional group label 'name=adapter_id_or_dir' for within-vs-between contrast.")
    p_a.add_argument("--out", default=None, help="Write receipt JSON to this path.")
    p_a.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_a.set_defaults(func=cmd_analyze)

    p_r = sub.add_parser("report", help="Render Markdown report from a receipt JSON.")
    p_r.add_argument("receipt", help="Path to receipt JSON.")
    p_r.set_defaults(func=cmd_report)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
