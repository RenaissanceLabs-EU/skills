"""Optional quiet ambient pad under the whole film: public/audio/pad.wav (mixed at volume 0.1).

  $VOICE_PY tools/pad.py        # any Python with numpy; then run tools/build.py again

A slow C major-seventh chord of detuned sine waves, faded in and out, as long as the film.
build.py turns it on when the file exists. Delete the file to turn it off.
"""
import json
import os
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scenes = json.load(open(os.path.join(ROOT, "src", "generated", "timings.json")))["scenes"]
total = sum(s["duration"] for s in scenes.values()) + 3
sr = 22050
t = np.arange(int(total * sr), dtype=np.float32) / sr
pad = np.zeros_like(t)
for f, amp in [(130.81, .5), (196.0, .35), (261.63, .3), (329.63, .22), (392.0, .15), (493.88, .09)]:
    for det in (-0.5, 0.0, 0.6):
        lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.04 + 0.011 * f / 100) * t + f)
        pad += (amp / 3 * lfo * np.sin(2 * np.pi * (f + det) * t)).astype(np.float32)
pad *= np.minimum(1, t / 5) * np.minimum(1, (total - t) / 6)
pad = pad / np.abs(pad).max() * 0.5
os.makedirs(os.path.join(ROOT, "public", "audio"), exist_ok=True)
with wave.open(os.path.join(ROOT, "public", "audio", "pad.wav"), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes((pad * 32767).astype("<i2").tobytes())
print(f"pad.wav {total:.1f} s. Run tools/build.py again (same provider) to switch it on.")
