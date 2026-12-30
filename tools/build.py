#!/usr/bin/env python3
"""Build https://skills.renaissancelabs.eu into docs/ from every */SKILL.md in this repo.

Standard library only (Python 3.9+). Run:
  python3 tools/build.py
"""
import datetime
import hashlib
import html
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs")
SITE = "https://skills.renaissancelabs.eu"
REPO = "https://github.com/RenaissanceLabs-EU/skills"
TODAY = datetime.date.today().isoformat()
e = lambda s: html.escape(str(s or ""), quote=True)

CATEGORY = {
    "training-strategy": ("Compute & Community", "compute"),
    "synthetic-training-data": ("Data & Hub", "data"),
    "astrideval": ("Evaluation & Trust", "trust"),
    "benchmark-search": ("Evaluation & Trust", "trust"),
    "metabench": ("Evaluation & Trust", "trust"),
    "hf-dataset-search": ("Data & Hub", "data"),
    "hf-model-search": ("Data & Hub", "data"),
    "hf-people-search": ("Data & Hub", "data"),
    "grader-audit": ("Evaluation & Trust", "trust"),
    "dataset-quality": ("Evaluation & Trust", "trust"),
    "multilingual-dataset-quality": ("Evaluation & Trust", "trust"),
    "lora-subspace": ("Evaluation & Trust", "trust"),
    "language-probe": ("Evaluation & Trust", "trust"),
    "tt-text-judge": ("Evaluation & Trust", "trust"),
    "nemotron-personas-builder": ("Data & Hub", "data"),
    "sv-open-data": ("Data & Hub", "data"),
    "sv-eval": ("Evaluation & Trust", "trust"),
    "explainer-video": ("Media & Teaching", "media"),
    "volunteer-gpu": ("Compute & Community", "compute"),
    "supercomputers": ("Compute & Community", "compute"),
    "open-data": ("Data & Hub", "data"),
    "renaissance-skill-finder": ("Agent Skill", "other"),
}

TAGLINE = {
    "training-strategy": "Choose a training method using data, reward signals and measured GPU constraints.",
    "synthetic-training-data": "Generate reproducible extraction, contrast, arithmetic and preference examples with source groups.",
    "astrideval": "Run and safely resume Swedish model evaluations with the native AstridEval runner, then compare every category with traceable scores and coverage.",
    "benchmark-search": "Find AI evaluations across registries and benchmark catalogs — multilingual search, purpose-aware ranking and evaluation planning.",
    "metabench": "Lean runner and native result-file reader for lm-eval and EuroEval: one Hugging Face model ID, a JSON benchmark list, and one table with harness versions (fails loud, zero regexes).",
    "hf-dataset-search": "Search metadata for every public dataset on the Hugging Face Hub — locally, by meaning or SQL.",
    "hf-model-search": "Search metadata for every public model on the Hugging Face Hub — base models, quantizations, licenses, no weights downloaded.",
    "hf-people-search": "Map organisations and publishers on the Hugging Face Hub and join them to their models and datasets.",
    "grader-audit": "Audit Harbor and Lean RL environments for split leaks, grader crashes, trivial-reply reward hacking, and vacuous theorems.",
    "dataset-quality": "Evaluate LLM pre-training and post-training datasets with multi-signal quality checks and a transparent 0–100 score.",
    "multilingual-dataset-quality": "Score local or Hugging Face datasets (0–100 + written reason) with COMPLIN-inspired per-language grammar checks across 27 languages, dataset-quality receipts, and propella-annotations dimensions.",
    "lora-subspace": "Measure weight-delta subspace convergence and layer localization across independent LoRA adapters of a base model.",
    "language-probe": "Zero-GPU tokenizer fertility, parity, and range-fetched embedding-row probe across languages for any Hugging Face model.",
    "tt-text-judge": "Traceable LLM-as-judge evaluator for Swedish text against the 30 writing rules of TT-språket — weighted rubric, verbatim evidence checks, multi-run ensembles, and human calibration.",
    "explainer-video": "Make narrated explainer videos in code, in English or Swedish: a script, a voice that writes sentence timings, Remotion scenes cued from them, and a captioned 1080p mp4.",
    "nemotron-personas-builder": "Build, audit, vibe-check, and export demographically grounded NeMo Data Designer synthetic persona datasets (SCB, SSB, and custom locales).",
    "sv-open-data": "Fetch live Swedish municipal & national statistics from Kolada API v3 and SCB PxWebAPI 2.0 and compile 100% Python-verified Swedish SFT, GRPO/RLVR, and table-RAG datasets.",
    "sv-eval": "Quick Swedish evaluation baseline: tiny language structure and flow, EuroEval-Quick-SV and AstridEval-Quick-SV, with explicit full-suite run instructions.",
    "volunteer-gpu": "Donate idle GPU compute (Docker workstations or rootless Apptainer + SLURM HPC clusters) to open AI evaluation, featuring Dan Saattrup Smart's EuroEval Volunteer Worker with hard GPU-hour budget caps and an isolation audit CLI.",
    "supercomputers": "Operate European and Nordic AI supercomputers (NAISS Berzelius, EuroHPC LUMI, and EuroHPC Leonardo) with live status & SSH checks, ControlMaster/certificate auth, storage/cache hygiene, and SLURM templates.",
    "open-data": "Fetch live official national & municipal statistics from open government APIs (launching with Sweden Kolada/SCB, Denmark StatBank, and Norway SSB PxWebAPI 2.0; extensible to all languages) and compile 100% Python-verified multilingual RLVR and grounded Table-RAG datasets.",
    "renaissance-skill-finder": "Meta-skill and live catalog router for skills.renaissancelabs.eu: discover, rank, and recommend Renaissance Labs AI lab skills on demand via skills.json with zero dependencies.",
}


def parse_frontmatter(text: str):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.S)
    if not m:
        return {}, text
    meta = {}
    cur_key = None
    for line in m.group(1).splitlines():
        if re.match(r"^[a-zA-Z0-9_-]+\s*:", line):
            k, v = line.split(":", 1)
            cur_key = k.strip()
            meta[cur_key] = v.strip().strip('"').strip("'")
        elif cur_key and line.startswith(" "):
            meta[cur_key] = (meta[cur_key] + " " + line.strip()).strip()
    return meta, m.group(2)


def inline_md(text: str) -> str:
    # Code spans first so we don't mangle inside them
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) >= 2:
            out.append(f"<code>{e(p[1:-1])}</code>")
        else:
            s = e(p)
            s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
            s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', s)
            out.append(s)
    return "".join(out)


def md_to_html(md: str) -> str:
    lines = md.splitlines()
    out = []
    i = 0
    in_ul = False

    def close_ul():
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    while i < len(lines):
        ln = lines[i]
        # Fenced code block
        if ln.strip().startswith("```"):
            close_ul()
            lang = ln.strip()[3:].strip()
            buf = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            code_txt = "\n".join(buf)
            out.append(
                f'<div class="codebox"><button class="copy" type="button">Copy</button>'
                f'<pre data-lang="{e(lang)}">{e(code_txt)}</pre></div>'
            )
            i += 1
            continue
        # Markdown table
        if "|" in ln and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:-]+\|[\s|:-]+\s*$", lines[i + 1]):
            close_ul()
            headers = [c.strip() for c in ln.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            th = "".join(f"<th>{inline_md(h)}</th>" for h in headers)
            tb = "".join("<tr>" + "".join(f"<td>{inline_md(c)}</td>" for c in r) + "</tr>" for r in rows)
            out.append(f'<div class="twrap"><table class="t"><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>')
            continue
        # Headings
        hm = re.match(r"^(#{1,4})\s+(.+)$", ln)
        if hm:
            close_ul()
            lvl = min(4, max(2, len(hm.group(1))))
            if len(hm.group(1)) == 1:
                i += 1
                continue  # skip H1 (rendered in page hero)
            out.append(f"<h{lvl}>{inline_md(hm.group(2).strip())}</h{lvl}>")
            i += 1
            continue
        # Bullet list
        bm = re.match(r"^\s*[-*]\s+(.+)$", ln)
        if bm:
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            item = [bm.group(1).strip()]
            i += 1
            while i < len(lines) and lines[i].startswith("  ") and not re.match(r"^\s*[-*]\s+", lines[i]):
                item.append(lines[i].strip())
                i += 1
            out.append(f"<li>{inline_md(' '.join(item))}</li>")
            continue
        # Blank line
        if not ln.strip():
            close_ul()
            i += 1
            continue
        # Paragraph
        close_ul()
        p = [ln.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("#", "```", "-", "*")) and "|" not in lines[i]:
            p.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline_md(' '.join(p))}</p>")
    close_ul()
    return "\n".join(out)


def discover_skills():
    skills = []
    for entry in sorted(os.listdir(ROOT)):
        sdir = os.path.join(ROOT, entry)
        md_path = os.path.join(sdir, "SKILL.md")
        if not os.path.isdir(sdir) or not os.path.isfile(md_path):
            continue
        raw = open(md_path, encoding="utf-8").read()
        meta, body = parse_frontmatter(raw)
        name = meta.get("name") or entry
        desc = meta.get("description") or ""
        h1_m = re.search(r"^#\s+(.+)$", body, re.M)
        title = h1_m.group(1).strip() if h1_m else name
        # First code block as quickstart preview
        cb_m = re.search(r"```(?:bash|sh)?\s*\n(.*?)```", body, re.S)
        quickstart = cb_m.group(1).strip() if cb_m else ""
        scripts = []
        tests = []
        for rdir, _, files in sorted(os.walk(sdir)):
            for fn in sorted(files):
                if fn.startswith(".") or "__pycache__" in rdir:
                    continue
                rel = os.path.relpath(os.path.join(rdir, fn), sdir)
                if rel.startswith("scripts/"):
                    scripts.append(rel)
                elif rel.startswith("tests/"):
                    tests.append(rel)
        cat_label, cat_slug = CATEGORY.get(name, ("Agent Skill", "other"))
        skills.append(
            {
                "folder": entry,
                "name": name,
                "title": title,
                "tagline": TAGLINE.get(name) or (desc.split(".")[0] + "."),
                "description": desc,
                "category": cat_label,
                "category_slug": cat_slug,
                "license_label": "MIT code · source data licenses" if name == "benchmark-search" else "MIT",
                "quickstart": quickstart,
                "scripts": scripts,
                "tests": tests,
                "lines": len(raw.splitlines()),
                "body_html": md_to_html(re.sub(r"\]\((references/[^)]+)\)", lambda m: f"]({REPO}/blob/main/{entry}/{m.group(1)})", body) if entry in ("sv-eval", "renaissance-skill-finder") else body),
                "url": f"/skill/{name}/",
                "github_url": f"{REPO}/tree/main/{entry}",
                "raw_url": f"https://raw.githubusercontent.com/RenaissanceLabs-EU/skills/main/{entry}/SKILL.md",
            }
        )
    return skills


CSS = """/* Renaissance Labs · Skills — warm paper, deep ink, Fraunces + mono, light/dark */
:root {
  --paper: #fdfaf3;
  --card: #f7f1e4;
  --ink: #1c1a17;
  --ink-soft: #625b52;
  --ink-faint: #958c80;
  --rule: #e6dfd1;
  --rule-strong: #d5cbb8;
  --gold: #9a7a48;
  --green: #1f6f43;
  --code-bg: #211e1a;
  --code-ink: #efe8da;
  --code-dim: #a79d8c;
  --shadow: 0 1px 2px rgba(28,26,23,.04), 0 8px 24px rgba(28,26,23,.05);
  --serif: 'Fraunces', 'Iowan Old Style', 'Palatino Linotype', Georgia, serif;
  --sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
  --mono: ui-monospace, 'SF Mono', Menlo, Consolas, monospace;
  --gutter: clamp(16px, 5vw, 56px);
}
[data-theme="dark"] {
  --paper: #161412;
  --card: #1f1c18;
  --ink: #efe8da;
  --ink-soft: #b6ada0;
  --ink-faint: #847b6f;
  --rule: #2e2923;
  --rule-strong: #3e3830;
  --gold: #c9a66b;
  --green: #6ee7a8;
  --code-bg: #100e0c;
  --shadow: 0 1px 2px rgba(0,0,0,.3), 0 10px 28px rgba(0,0,0,.35);
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--paper); color: var(--ink); font-family: var(--sans); font-size: 16.5px; line-height: 1.6; }
a { color: inherit; text-decoration-color: var(--gold); text-underline-offset: 3px; }
a:hover { color: var(--gold); }
.skip { position: absolute; left: -9999px; }
.skip:focus { left: 16px; top: 12px; background: var(--ink); color: var(--paper); padding: 8px 12px; border-radius: 6px; z-index: 99; }
.wrap { max-width: 1040px; margin: 0 auto; padding: 0 var(--gutter); }

header.bar {
  position: sticky; top: 0; z-index: 20;
  display: flex; justify-content: space-between; align-items: center; gap: 16px;
  padding: 14px var(--gutter); border-bottom: 1px solid var(--rule);
  background: color-mix(in srgb, var(--paper) 92%, transparent); backdrop-filter: blur(8px);
}
.brand { display: inline-flex; align-items: center; gap: 10px; font-family: var(--serif); font-size: 17px; font-weight: 500; text-decoration: none; color: var(--ink); }
.brand img { width: 26px; height: 26px; border-radius: 6px; }
header.bar nav { display: flex; align-items: center; gap: 18px; font-size: 14px; color: var(--ink-soft); flex-wrap: wrap; }
header.bar nav a { text-decoration: none; }
header.bar nav a[aria-current="page"] { color: var(--ink); font-weight: 600; }
header.bar nav a.ext { color: var(--ink-faint); }
header.bar nav a:hover { color: var(--ink); }
.theme { border: 1px solid var(--rule); background: transparent; color: var(--ink-soft); width: 32px; height: 32px; border-radius: 99px; display: inline-flex; align-items: center; justify-content: center; cursor: pointer; }
.theme:hover { color: var(--ink); border-color: var(--rule-strong); }
.theme svg { width: 15px; height: 15px; }

.hero { padding: clamp(44px, 7vw, 84px) 0 clamp(28px, 4vw, 44px); }
.eyebrow { font-family: var(--mono); font-size: 12.5px; color: var(--gold); letter-spacing: .04em; text-transform: uppercase; margin: 0; }
h1 { font-family: var(--serif); font-weight: 500; letter-spacing: -.02em; font-size: clamp(34px, 5.6vw, 58px); line-height: 1.06; margin: 12px 0 18px; max-width: 18ch; text-wrap: balance; }
h1 em { font-style: italic; color: var(--gold); }
.lede { font-size: clamp(17px, 2vw, 20px); color: var(--ink-soft); max-width: 62ch; margin: 0 0 26px; }

.install-box {
  background: var(--card); border: 1px solid var(--rule-strong); border-radius: 14px;
  padding: 18px 20px; box-shadow: var(--shadow); margin: 22px 0 28px;
}
.tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
.tab {
  font-family: var(--mono); font-size: 12px; padding: 6px 12px; border-radius: 99px;
  border: 1px solid var(--rule-strong); background: var(--paper); color: var(--ink-soft); cursor: pointer;
}
.tab.on, .tab[aria-selected="true"] { background: var(--ink); color: var(--paper); border-color: var(--ink); }
.pane[hidden] { display: none; }

.stats {
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 0;
  border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); margin: 28px 0 36px;
}
.stat { padding: 18px 16px 16px 0; display: flex; flex-direction: column; gap: 4px; }
.stat + .stat { padding-left: 18px; border-left: 1px solid var(--rule); }
.stat b { font-family: var(--serif); font-size: clamp(24px, 3.2vw, 32px); font-weight: 500; line-height: 1.1; }
.stat span { font-size: 13px; color: var(--ink-soft); }

.controls { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin: 0 0 22px; }
.search { flex: 1 1 260px; display: flex; align-items: center; gap: 8px; background: var(--card); border: 1px solid var(--rule-strong); border-radius: 10px; padding: 9px 13px; }
.search input { border: 0; background: transparent; color: var(--ink); font: inherit; font-size: 15px; width: 100%; outline: none; }
.chips { display: flex; gap: 8px; flex-wrap: wrap; }
.chip { font-size: 13px; padding: 7px 13px; border-radius: 99px; border: 1px solid var(--rule-strong); background: var(--paper); color: var(--ink-soft); cursor: pointer; }
.chip.on { background: var(--ink); color: var(--paper); border-color: var(--ink); }

.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 18px; }
.card {
  display: flex; flex-direction: column; gap: 12px; padding: 20px; border-radius: 14px;
  border: 1px solid var(--rule-strong); background: var(--card); text-decoration: none;
  color: inherit; box-shadow: var(--shadow); transition: transform .12s ease, border-color .12s ease;
}
.card:hover { transform: translateY(-2px); border-color: var(--gold); color: inherit; }
.card .top { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12px; color: var(--ink-faint); font-family: var(--mono); }
.card h3 { font-family: var(--mono); font-size: 18px; font-weight: 600; margin: 0; color: var(--ink); }
.card .sum { font-size: 14.5px; line-height: 1.5; color: var(--ink-soft); margin: 0; flex: 1; }
.facts { display: flex; flex-wrap: wrap; gap: 6px; }
.pill { font-size: 11.5px; line-height: 1; padding: 5px 9px; border-radius: 99px; border: 1px solid var(--rule-strong); color: var(--ink-soft); background: var(--paper); font-family: var(--mono); }
.pill.green { border-color: color-mix(in srgb, var(--green) 45%, var(--rule)); color: var(--green); background: color-mix(in srgb, var(--green) 9%, var(--paper)); font-weight: 600; }
.card .meta { display: flex; justify-content: space-between; padding-top: 10px; border-top: 1px solid var(--rule); font-size: 12.5px; color: var(--ink-faint); }

.codebox { position: relative; background: var(--code-bg); color: var(--code-ink); border-radius: 10px; padding: 14px 16px; margin: 12px 0; overflow-x: auto; }
.codebox pre { margin: 0; font-family: var(--mono); font-size: 13px; line-height: 1.55; white-space: pre; }
.copy {
  position: absolute; top: 9px; right: 9px; font-family: var(--mono); font-size: 11px;
  padding: 4px 9px; border-radius: 6px; border: 1px solid rgba(255,255,255,.18);
  background: rgba(255,255,255,.08); color: var(--code-ink); cursor: pointer;
}
.copy:hover { background: rgba(255,255,255,.18); }

.sec { margin-top: 44px; padding-top: 28px; border-top: 1px solid var(--rule); }
h2 { font-family: var(--serif); font-weight: 500; font-size: clamp(24px, 3.2vw, 32px); margin: 0 0 14px; letter-spacing: -.01em; }
h3 { font-family: var(--serif); font-weight: 500; font-size: 20px; margin: 22px 0 8px; }
.prose { max-width: 72ch; }
.prose code { font-family: var(--mono); font-size: .88em; background: var(--card); border: 1px solid var(--rule); padding: 1px 5px; border-radius: 5px; }
.prose ul { padding-left: 20px; }
.prose li { margin: 6px 0; }
.twrap { overflow-x: auto; margin: 14px 0; }
table.t { width: 100%; border-collapse: collapse; font-size: 14.5px; }
table.t th, table.t td { text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--rule); vertical-align: top; }
table.t th { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--ink-faint); font-family: var(--mono); }

.detail-grid { display: grid; grid-template-columns: minmax(0, 1fr) 270px; gap: 36px; align-items: start; margin-top: 24px; }
.side { background: var(--card); border: 1px solid var(--rule-strong); border-radius: 14px; padding: 18px; }
.side dl { margin: 0; }
.side div { padding: 10px 0; border-top: 1px solid var(--rule); }
.side div:first-child { border-top: 0; padding-top: 0; }
.side dt { font-family: var(--mono); font-size: 11.5px; text-transform: uppercase; color: var(--ink-faint); }
.side dd { margin: 4px 0 0; font-size: 14px; overflow-wrap: anywhere; }
.crumbs { font-size: 13.5px; color: var(--ink-faint); margin: 24px 0 8px; }
.btn { display: inline-flex; align-items: center; gap: 8px; padding: 9px 16px; border-radius: 99px; background: var(--ink); color: var(--paper); text-decoration: none; font-size: 14px; font-weight: 500; }
.btn:hover { opacity: .88; color: var(--paper); }
.btn.ghost { background: transparent; color: var(--ink); border: 1px solid var(--rule-strong); }
.btn.ghost:hover { border-color: var(--ink); color: var(--ink); }
.actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 18px; }

footer.foot { margin-top: 72px; padding: 28px 0 44px; border-top: 1px solid var(--rule); display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; font-size: 13.5px; color: var(--ink-faint); }
.foot-links { display: flex; gap: 16px; flex-wrap: wrap; }
.foot-links a { text-decoration: none; }

@media (max-width: 820px) {
  .stats { grid-template-columns: repeat(2, 1fr); }
  .stat:nth-child(3) { border-left: 0; padding-left: 0; border-top: 1px solid var(--rule); }
  .stat:nth-child(4) { border-top: 1px solid var(--rule); }
  .detail-grid { grid-template-columns: 1fr; }
}
"""

JS = """(function () {
  var root = document.documentElement;
  var tbtn = document.getElementById('theme');
  if (tbtn) tbtn.addEventListener('click', function () {
    var dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch (e) {}
  });
  document.querySelectorAll('.copy').forEach(function (b) {
    b.addEventListener('click', function () {
      var text = b.parentNode.querySelector('pre').innerText;
      (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(function () {
        b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1400);
      }, function () { b.textContent = 'Select & copy'; });
    });
  });
  document.querySelectorAll('.install-box').forEach(function (box) {
    var tabs = box.querySelectorAll('.tab'), panes = box.querySelectorAll('.pane');
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () {
        tabs.forEach(function (x, j) { x.classList.toggle('on', j === i); x.setAttribute('aria-selected', j === i ? 'true' : 'false'); });
        panes.forEach(function (p, j) { p.hidden = j !== i; });
      });
    });
  });
  var q = document.getElementById('q'), grid = document.getElementById('grid');
  if (!grid) return;
  var cards = Array.prototype.slice.call(grid.children);
  var chips = Array.prototype.slice.call(document.querySelectorAll('.chip[data-cat]'));
  var cat = '';
  function apply() {
    var terms = (q ? q.value : '').toLowerCase().split(/\\s+/).filter(Boolean);
    var shown = 0;
    cards.forEach(function (c) {
      var ok = (!cat || c.dataset.cat === cat) && terms.every(function (t) { return c.dataset.s.indexOf(t) >= 0; });
      c.hidden = !ok;
      if (ok) shown++;
    });
    var empty = document.getElementById('none');
    if (empty) empty.hidden = shown > 0;
  }
  if (q) q.addEventListener('input', apply);
  chips.forEach(function (ch) {
    ch.addEventListener('click', function () {
      cat = ch.dataset.cat;
      chips.forEach(function (x) { x.classList.toggle('on', x === ch); });
      apply();
    });
  });
})();
"""

MOON = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><path d="M13.5 9.6A5.8 5.8 0 0 1 6.4 2.5a5.8 5.8 0 1 0 7.1 7.1z"/></svg>'


def shell(path, title, desc, body, current="home", ver="1", og_image=None, og_alt=None):
    url = SITE + path
    img_tags = ""
    if og_image:
        img_url = og_image if og_image.startswith("http") else (SITE + og_image)
        alt_txt = og_alt or title
        img_tags = f"""
<meta property="og:image" content="{e(img_url)}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{e(alt_txt)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{e(title)}">
<meta name="twitter:description" content="{e(desc)}">
<meta name="twitter:image" content="{e(img_url)}">
<meta name="twitter:image:alt" content="{e(alt_txt)}">"""
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title>
<meta name="description" content="{e(desc)}">
<link rel="canonical" href="{url}">
<meta property="og:site_name" content="Renaissance Labs · Skills">
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(desc)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{url}">
<meta property="og:locale" content="en_GB">{img_tags}
<link rel="icon" href="/assets/favicon.png">
<script>try{{var t=localStorage.getItem('theme');if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<link rel="stylesheet" href="/styles.css?v={ver}">
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="bar">
  <a class="brand" href="/"><img src="/assets/mark.png" alt="" width="26" height="26"><span>Renaissance Labs &middot; Skills</span></a>
  <nav aria-label="Main">
    <a href="/"{' aria-current="page"' if current == 'home' else ''}>Directory</a>
    <a href="#how">How it works</a>
    <a class="ext" href="https://practice.renaissancelabs.eu/">Practice</a>
    <a class="ext" href="https://math.renaissancelabs.eu/">Math</a>
    <a class="ext" href="https://code.renaissancelabs.eu/">Code</a>
    <a class="ext" href="https://labs.renaissancelabs.eu/">Labs</a>
    <a class="ext" href="{REPO}">GitHub</a>
    <button class="theme" id="theme" type="button" aria-label="Switch theme">{MOON}</button>
  </nav>
</header>
<main id="main">
{body}
</main>
<footer class="foot wrap">
  <span class="brand"><img src="/assets/mark.png" alt="" width="22" height="22"> Renaissance Labs &middot; Open Agent Skills &middot; MIT</span>
  <div class="foot-links">
    <a href="/skills.json">skills.json</a>
    <a href="/llms.txt">llms.txt</a>
    <a href="{REPO}">GitHub</a>
    <a href="https://renaissancelabs.eu/">renaissancelabs.eu</a>
  </div>
</footer>
<script src="/app.js?v={ver}" defer></script>
</body>
</html>
"""
    out_path = os.path.join(OUT, path.strip("/"), "index.html") if path != "/" else os.path.join(OUT, "index.html")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(doc)


def install_widget(skill_folder=None):
    if skill_folder:
        cc = f"git clone {REPO}.git ~/.renaissance-skills\nln -s ~/.renaissance-skills/{skill_folder} ~/.claude/skills/{skill_folder}"
        codex = f"git clone {REPO}.git ~/.renaissance-skills\nln -s ~/.renaissance-skills/{skill_folder} ~/.codex/skills/{skill_folder}"
        npx = f"npx skills add RenaissanceLabs-EU/skills --skill {skill_folder}"
        raw = f"curl -fsSL https://raw.githubusercontent.com/RenaissanceLabs-EU/skills/main/{skill_folder}/SKILL.md"
    else:
        cc = f"git clone {REPO}.git ~/.renaissance-skills\nfor d in ~/.renaissance-skills/*/SKILL.md; do s=$(basename \"$(dirname \"$d\")\"); ln -sfn \"$(dirname \"$d\")\" ~/.claude/skills/\"$s\"; done"
        codex = f"git clone {REPO}.git ~/.renaissance-skills\nfor d in ~/.renaissance-skills/*/SKILL.md; do s=$(basename \"$(dirname \"$d\")\"); ln -sfn \"$(dirname \"$d\")\" ~/.codex/skills/\"$s\"; done"
        npx = "npx skills add RenaissanceLabs-EU/skills"
        raw = f"git clone {REPO}.git\n# Point any agent at <skill>/SKILL.md"
    return f"""<div class="install-box">
  <div class="tabs" role="tablist">
    <button class="tab on" type="button" role="tab" aria-selected="true">npx skills</button>
    <button class="tab" type="button" role="tab" aria-selected="false">Claude Code</button>
    <button class="tab" type="button" role="tab" aria-selected="false">Codex / OpenCode</button>
    <button class="tab" type="button" role="tab" aria-selected="false">Raw / Any Agent</button>
  </div>
  <div class="pane"><div class="codebox"><button class="copy" type="button">Copy</button><pre>{e(npx)}</pre></div></div>
  <div class="pane" hidden><div class="codebox"><button class="copy" type="button">Copy</button><pre>{e(cc)}</pre></div></div>
  <div class="pane" hidden><div class="codebox"><button class="copy" type="button">Copy</button><pre>{e(codex)}</pre></div></div>
  <div class="pane" hidden><div class="codebox"><button class="copy" type="button">Copy</button><pre>{e(raw)}</pre></div></div>
</div>"""


def main():
    skills = discover_skills()
    # Preserve existing brand assets before rebuilding OUT
    preserved_assets = {}
    for asset in ("mark.png", "favicon.png"):
        existing = os.path.join(OUT, "assets", asset)
        if os.path.isfile(existing):
            preserved_assets[asset] = open(existing, "rb").read()

    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(os.path.join(OUT, "assets"), exist_ok=True)
    # Copy Renaissance Labs mark + favicon from sibling repo or preserved bytes
    for asset in ("mark.png", "favicon.png"):
        src = os.path.join(os.path.dirname(ROOT), "renaissancelabs.eu", "assets", asset)
        dst = os.path.join(OUT, "assets", asset)
        if os.path.isfile(src):
            shutil.copy(src, dst)
        elif asset in preserved_assets:
            open(dst, "wb").write(preserved_assets[asset])

    # Generate 1200x630 Open Graph social preview PNGs (if Pillow is available)
    og_paths = {}
    try:
        import sys as _sys
        _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import og_cards
        mark_file = os.path.join(OUT, "assets", "mark.png")
        og_paths = og_cards.generate_all(skills, OUT, mark_file if os.path.isfile(mark_file) else None)
    except Exception as exc:
        print(f"Note: skipped OG card generation ({exc})")

    open(os.path.join(OUT, "styles.css"), "w", encoding="utf-8").write(CSS)
    open(os.path.join(OUT, "app.js"), "w", encoding="utf-8").write(JS)
    ver = hashlib.md5((CSS + JS).encode()).hexdigest()[:8]

    # Home page
    cards_html = []
    for s in skills:
        search_txt = " ".join([s["name"], s["title"], s["tagline"], s["description"], s["category"]]).lower()
        pills = [f'<span class="pill">{e(s["category"])}</span>', f'<span class="pill green">{e(s["license_label"])}</span>']
        if s["scripts"]:
            pills.append(f'<span class="pill">{len(s["scripts"])} script{"s" if len(s["scripts"]) != 1 else ""}</span>')
        if s["tests"]:
            pills.append(f'<span class="pill">{len(s["tests"])} test{"s" if len(s["tests"]) != 1 else ""}</span>')
        cards_html.append(
            f'<a class="card" href="{s["url"]}" data-cat="{e(s["category_slug"])}" data-s="{e(search_txt)}">'
            f'<div class="top"><span>RenaissanceLabs-EU/skills</span><span>SKILL.md</span></div>'
            f'<h3>{e(s["name"])}</h3>'
            f'<p class="sum">{e(s["tagline"])}</p>'
            f'<div class="facts">{"".join(pills)}</div>'
            f'<div class="meta"><span>Read docs &amp; install &rarr;</span><span>{s["lines"]} lines</span></div></a>'
        )

    cats = sorted({(s["category_slug"], s["category"]) for s in skills})
    cat_chips = '<button class="chip on" type="button" data-cat="">All</button>' + "".join(
        f'<button class="chip" type="button" data-cat="{e(sl)}">{e(lb)}</button>' for sl, lb in cats
    )

    home_body = f"""<div class="wrap">
  <section class="hero">
    <p class="eyebrow">Renaissance Labs &middot; Open Agent Skills</p>
    <h1>Skills for agents that <em>build intelligence</em>.</h1>
    <p class="lede">Self-contained <code>SKILL.md</code> packages and Python tools for dataset discovery, model research, benchmark search, and RL grader auditing. Built for frontier and open labs; MIT code with source-specific data licenses.</p>
    {install_widget()}
    <div class="stats">
      <div class="stat"><b>{len(skills)}</b><span>open skills</span></div>
      <div class="stat"><b>0</b><span>core dependencies</span></div>
      <div class="stat"><b>MIT</b><span>code licence</span></div>
      <div class="stat"><b>Local</b><span>no data leaves your machine</span></div>
    </div>
  </section>

  <section aria-label="Skill directory">
    <div class="controls">
      <label class="search"><input id="q" type="search" placeholder="Search skills (benchmarks, datasets, models, graders…)" autocomplete="off"></label>
      <div class="chips">{cat_chips}</div>
    </div>
    <div class="grid" id="grid">{"".join(cards_html)}</div>
    <p id="none" hidden style="color:var(--ink-faint);text-align:center;padding:36px 0;">No skills match that filter.</p>
  </section>

  <section class="sec prose" id="how">
    <h2>How a skill works</h2>
    <p>Each skill is a single folder containing a <code>SKILL.md</code> (instructions and honest limits for the agent) plus standard-library Python scripts. There is no lock-in, no hosted API, and no telemetry.</p>
    <ul>
      <li><strong>Works across agents:</strong> compatible with Claude Code, Codex, OpenCode, Antigravity, Cursor, and the open <code>npx skills</code> convention.</li>
      <li><strong>Auditable by reading one file:</strong> every skill declares what it measures, where its data comes from, and what it does <em>not</em> check.</li>
      <li><strong>Open to contributions:</strong> add a folder with a <code>SKILL.md</code> and open a pull request on <a href="{REPO}">GitHub</a>.</li>
    </ul>
  </section>
</div>"""
    shell(
        "/",
        "Renaissance Labs · Open Agent Skills",
        "Open-source SKILL.md packages for AI labs: benchmark discovery, Hugging Face dataset/model/org search, Swedish open data, volunteer GPU compute, and RL grader auditing.",
        home_body,
        "home",
        ver,
        og_image=og_paths.get("home"),
        og_alt="Renaissance Labs · Open Agent Skills directory",
    )

    # Individual skill pages
    for s in skills:
        files_html = "".join(f'<li><code>{e(f)}</code></li>' for f in (["SKILL.md"] + s["scripts"] + s["tests"]))
        body = f"""<div class="wrap">
  <p class="crumbs"><a href="/">Skills</a> / <span>{e(s["name"])}</span></p>
  <header class="hero" style="padding-top:16px;padding-bottom:18px;">
    <p class="eyebrow">{e(s["category"])}</p>
    <h1 style="max-width:22ch;">{e(s["name"])}</h1>
    <p class="lede">{e(s["description"])}</p>
    <div class="actions">
      <a class="btn" href="{e(s["github_url"])}">View on GitHub</a>
      <a class="btn ghost" href="{e(s["raw_url"])}">Raw SKILL.md</a>
    </div>
  </header>
  {install_widget(s["folder"])}
  <div class="detail-grid">
    <article class="prose">{s["body_html"]}</article>
    <aside class="side"><dl>
      <div><dt>Package</dt><dd><code>RenaissanceLabs-EU/skills/{e(s["folder"])}</code></dd></div>
      <div><dt>Category</dt><dd>{e(s["category"])}</dd></div>
      <div><dt>Licence</dt><dd><span class="pill green">{e(s["license_label"])}</span></dd></div>
      <div><dt>Files</dt><dd><ul style="margin:4px 0 0;padding-left:18px;">{files_html}</ul></dd></div>
      <div><dt>Updated</dt><dd>{TODAY}</dd></div>
    </dl></aside>
  </div>
</div>"""
        shell(
            s["url"],
            f"{s['name']} · Renaissance Labs Skills",
            s["tagline"],
            body,
            "detail",
            ver,
            og_image=og_paths.get(s["name"]),
            og_alt=f"{s['name']} — {s['tagline']}",
        )

    # Machine-readable catalog + GitHub Pages files
    catalog = [
        {k: s[k] for k in ("name", "title", "tagline", "description", "category", "license_label", "scripts", "tests", "github_url", "raw_url")}
        | {"url": SITE + s["url"]}
        for s in skills
    ]
    open(os.path.join(OUT, "skills.json"), "w", encoding="utf-8").write(json.dumps({"generated": TODAY, "count": len(catalog), "skills": catalog}, indent=2) + "\n")
    llms = ["# Renaissance Labs Skills", "", f"> {len(skills)} open-source agent skills for AI labs. MIT code; bundled metadata retains upstream licenses.", ""]
    for s in skills:
        llms.append(f"- [{s['name']}]({SITE}{s['url']}): {s['tagline']} (Raw: {s['raw_url']})")
    open(os.path.join(OUT, "llms.txt"), "w", encoding="utf-8").write("\n".join(llms) + "\n")
    urls = [SITE + "/"] + [SITE + s["url"] for s in skills]
    open(os.path.join(OUT, "sitemap.xml"), "w", encoding="utf-8").write(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{u}</loc><lastmod>{TODAY}</lastmod></url>\n" for u in urls)
        + "</urlset>\n"
    )
    open(os.path.join(OUT, "robots.txt"), "w", encoding="utf-8").write(f"User-agent: *\nAllow: /\nSitemap: {SITE}/sitemap.xml\n")
    open(os.path.join(OUT, "CNAME"), "w", encoding="utf-8").write("skills.renaissancelabs.eu\n")
    open(os.path.join(OUT, ".nojekyll"), "w", encoding="utf-8").write("")
    print(f"Built {len(skills)} skills into {OUT} ({SITE})")


if __name__ == "__main__":
    main()
