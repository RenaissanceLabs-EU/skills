#!/usr/bin/env python3
"""Start a new explainer video project from the template.

  python3 scripts/new_video.py <target-dir> --id <video-id> --title "Title" [--lang en|sv] [--keep-demo]

Copies template/ to <target-dir>, writes a starter script.json (or keeps the demo film with
--keep-demo), and builds estimate timings so stills and the studio work right after `npm install`.
Standard library only (Python 3.9+).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(os.path.dirname(HERE), "template")

STARTER = {
    "en": [
        ("hook", "TODO chapter title", ["TODO: open on a moment the viewer recognises. No greeting, no \"in this video\".",
                                         "TODO: say what this film is about, in one sentence."]),
        ("idea", "TODO chapter title", ["TODO: the one idea of this scene, said for the ear.", "TODO: an example."]),
        ("close", "TODO chapter title", ["TODO: the one thing to remember."]),
    ],
    "sv": [
        ("hook", "TODO kapitelrubrik", ["TODO: börja i ett ögonblick som tittaren känner igen. Ingen hälsning, inget \"i den här filmen\".",
                                        "TODO: säg vad filmen handlar om, i en mening."]),
        ("idea", "TODO kapitelrubrik", ["TODO: scenens enda idé, skriven för örat.", "TODO: ett exempel."]),
        ("close", "TODO kapitelrubrik", ["TODO: det enda tittaren ska minnas."]),
    ],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target")
    ap.add_argument("--id", required=True, help="lowercase letters, digits, hyphens; names the output files")
    ap.add_argument("--title", required=True)
    ap.add_argument("--lang", default="en", choices=["en", "sv"])
    ap.add_argument("--keep-demo", action="store_true", help="keep the demo script and its three scenes as a worked example")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", a.id):
        raise SystemExit("--id: lowercase letters, digits and hyphens only")
    target = os.path.abspath(os.path.expanduser(a.target))
    if os.path.exists(target) and os.listdir(target):
        raise SystemExit(f"{target} exists and is not empty")
    shutil.copytree(TEMPLATE, target, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("node_modules", "out", "audio", "generated", "__pycache__", ".DS_Store"))
    spath = os.path.join(target, "script.json")
    script = json.load(open(spath, encoding="utf-8"))
    script.update(id=a.id, title=a.title, lang=a.lang)
    if not a.keep_demo:
        script["scenes"] = [{"id": i, "chapter": c, "say": s} for i, c, s in STARTER[a.lang]]
        src = os.path.join(target, "src", "scenes.tsx")
        text = open(src, encoding="utf-8").read()
        # keep the demo components as reference, but map no scene to them: every scene starts as plain text
        text = re.sub(r"export const SCENES: Record<string, React\.FC> = \{.*?\n\};",
                      "export const SCENES: Record<string, React.FC> = {\n"
                      "  // hook: withScene(\"hook\", HookInner),   <- add one line per scene as you build its picture\n};",
                      text, flags=re.S)
        open(src, "w", encoding="utf-8").write(text)
    with open(spath, "w", encoding="utf-8") as fh:
        json.dump(script, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    subprocess.run([sys.executable, os.path.join(target, "tools", "build.py")], check=True)
    print(f"\nCreated {target}\nNext:\n  cd {target} && npm install\n  node tools/stills.mjs        # then open out/stills/*.png")


if __name__ == "__main__":
    sys.exit(main())
