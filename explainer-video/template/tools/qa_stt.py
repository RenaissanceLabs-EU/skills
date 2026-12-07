"""Listen to the built narration with speech recognition and compare it with the script.

  $VOICE_PY tools/qa_stt.py [scene-id ...] [--below 0.8]

Prints SAID (script) and HEARD (recognised) with the share of script words that were heard.
A low score means "listen to this line", not "this line is wrong": the recogniser also
stumbles on numbers, names and foreign words. Needs offline_voice_agent (Parakeet) in $VOICE_PY.
"""
import json
import os
import re
import sys

from offline_voice_agent.models import ParakeetRecognizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[1:]
below = float(args.pop(args.index("--below") + 1)) if "--below" in args else 0.8
only = [x for x in args if x != "--below"]
index = json.load(open(os.path.join(ROOT, "audio", "index.json"), encoding="utf-8"))
norm = lambda s: re.findall(r"\w+", s.lower())
rec = ParakeetRecognizer()
scores, low = [], []
for row in index:
    if only and row["scene"] not in only:
        continue
    heard = rec.transcribe(os.path.join(ROOT, row["wav"]))
    said, got = norm(row["text"]), set(norm(heard))
    hit = sum(w in got for w in said) / max(1, len(said))
    scores.append(hit)
    if hit < below:
        low.append(f"{row['scene']}[{row['line']}]")
    print(f"{row['scene']}[{row['line']}] {hit:4.0%}  SAID : {row['text']}\n{'':14}HEARD: {heard}", flush=True)
print(f"mean {sum(scores) / max(1, len(scores)):.0%} over {len(scores)} lines; below {below:.0%}: {', '.join(low) or 'none'}")
