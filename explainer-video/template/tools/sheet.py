#!/usr/bin/env python3
"""Contact sheet of a scene's stills, to review a whole scene in one image.

  python3 tools/sheet.py <scene-id> [--cols 3]      ->  out/stills/sheet-<scene-id>.png

Uses ffmpeg. Run tools/stills.mjs for the scene first.
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[1:]
cols = int(args.pop(args.index("--cols") + 1)) if "--cols" in args else 3
sid = [x for x in args if x != "--cols"][0]
names = sorted(glob.glob(os.path.join(ROOT, "out", "stills", f"*-{sid}-l*.png")))
if not names:
    raise SystemExit(f"no stills for scene {sid}; run: node tools/stills.mjs {sid}")
rows = -(-len(names) // cols)
out = os.path.join(ROOT, "out", "stills", f"sheet-{sid}.png")
cmd = ["ffmpeg", "-loglevel", "error", "-y"]
for n in names:
    cmd += ["-i", n]
graph = "".join(f"[{i}:v]scale=640:-1[s{i}];" for i in range(len(names)))
graph += "".join(f"[s{i}]" for i in range(len(names))) + f"concat=n={len(names)}:v=1:a=0,tile={cols}x{rows}:padding=6:color=black"
subprocess.run(cmd + ["-filter_complex", graph, "-frames:v", "1", out], check=True)
print(out, f"({len(names)} stills)")
