#!/usr/bin/env python3
"""Narration and timings: script.json -> one wav per scene + src/generated/timings.json.

  python3 tools/build.py [--provider estimate|say|kokoro|supertonic|eleven]
                         [--voice NAME] [--speed X] [--only SCENE ...] [--force]

Providers
  estimate    no audio; line lengths from word count. No dependencies. Default.
  say         macOS built-in voice (Samantha for en, Alva for sv). Draft quality, stays on the machine.
  kokoro      local Kokoro voice through $VOICE_PY (English).
  supertonic  local Supertonic voice through $VOICE_PY (Swedish and English).
  eleven      ElevenLabs. ELEVENLABS_API_KEY and ELEVEN_VOICE_ID in .env. Refused unless
              script.json has "public": true, because the narration text leaves the machine.

Writes
  public/audio/<scene>.wav       narration with the pauses baked in (not for estimate)
  src/generated/timings.json     start and end of every line; the scenes are cued from this
  audio/                         per-line cache + index.json (used by tools/qa_stt.py)
  out/<id>.srt, out/<id>.chapters.txt

Only lines whose spoken text, voice or speed changed are synthesised again.
Standard library only (Python 3.9+); every provider except estimate also needs ffmpeg.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATE = 24000
FPS = 30
LEAD, TAIL = 0.9, 0.8          # silence before the first and after the last line of a scene
GAP_SENTENCE, GAP_CLAUSE = 0.85, 0.4
WORDS_PER_SECOND = 2.5         # estimate provider
CAPTION_CHARS = 110            # longer lines are shown as several captions
SAY_VOICES = {"en": "Samantha", "sv": "Alva"}
LOCAL_DEFAULT_VOICE = {"kokoro": "af_heart", "supertonic": "F1"}
TRIM = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.08,areverse,"
        "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.12,areverse,")


def load_script():
    with open(os.path.join(ROOT, "script.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    ids = [s["id"] for s in data["scenes"]]
    bad = [i for i in ids if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", i)]
    if bad or len(set(ids)) != len(ids):
        raise SystemExit(f"script.json: scene ids must be unique and lowercase letters, digits or hyphens ({bad or 'duplicate id'})")
    for sc in data["scenes"]:
        sc["say"] = [{"text": ln} if isinstance(ln, str) else ln for ln in sc["say"]]
        if not any(ln.get("text") for ln in sc["say"]):
            raise SystemExit(f"script.json: scene {sc['id']} has no narration")
    return data


def spoken(line, lang, lexicon):
    """What is read aloud: `say` if given, else the text with the lexicon's whole-word fixes."""
    if line.get("say"):
        return line["say"]
    text = line["text"]
    for word, fix in lexicon.get(lang, {}).items():
        text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", fix, text)
    return text


def gap_after(text):
    return GAP_SENTENCE if text.rstrip().endswith((".", ":", "?", "!", "”", '"')) else GAP_CLAUSE


def caption_spans(text, a, b):
    """Split a long line at sentence or clause ends; share its time by character count."""
    if len(text) <= CAPTION_CHARS:
        return [[round(a, 3), round(b, 3), text]]
    pieces = re.split(r"(?<=[.!?:;,])\s+", text)
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > CAPTION_CHARS:
            chunks.append(cur)
            cur = p
        else:
            cur = (cur + " " + p).strip()
    chunks.append(cur)
    total, t, out = sum(len(c) for c in chunks), a, []
    for c in chunks:
        d = (b - a) * len(c) / total
        out.append([round(t, 3), round(t + d, 3), c])
        t += d
    return out


# ---------- wav helpers ----------
def read_wav(path):
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise SystemExit(f"{path}: expected {RATE} Hz mono 16-bit")
        return w.readframes(w.getnframes())


def write_wav(path, pcm):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def silence(seconds):
    return b"\x00\x00" * int(round(seconds * RATE))


def normalize(src, dst):
    """Any audio file -> 24 kHz mono 16-bit wav, silence trimmed at both ends, even loudness."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1",
                    "-af", TRIM + "loudnorm=I=-18:TP=-2:LRA=11", "-ar", str(RATE), "-sample_fmt", "s16", dst], check=True)


def load_env():
    env = dict(os.environ)
    path = os.path.join(ROOT, ".env")
    if os.path.exists(path):
        for raw in open(path, encoding="utf-8"):
            if "=" in raw and not raw.lstrip().startswith("#"):
                k, v = raw.strip().split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("'\""))
    return env


# ---------- providers: each writes job["raw"] for jobs [{text, raw, lang}] ----------
def synth_say(jobs, a):
    for j in jobs:
        cmd = ["say", "-v", a.voice or SAY_VOICES.get(j["lang"], "Samantha")]
        if a.speed:
            cmd += ["-r", str(int(175 * a.speed))]
        subprocess.run(cmd + ["-o", j["raw"], j["text"]], check=True)


def synth_local(jobs, a):
    py = os.environ.get("VOICE_PY")
    if not py or not os.path.exists(py):
        raise SystemExit(f"{a.provider}: set VOICE_PY to the Python of a voice-agent environment "
                         "(https://github.com/BirgerMoell/voice-agent), e.g. export VOICE_PY=~/voice-agent/.venv/bin/python")
    if a.provider == "kokoro" and any(j["lang"] != "en" for j in jobs):
        raise SystemExit("kokoro is set up for English here; use supertonic, say or eleven for Swedish")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"engine": a.provider, "voice": a.voice or LOCAL_DEFAULT_VOICE[a.provider], "speed": a.speed or 0.95, "jobs": jobs}, fh)
    try:
        subprocess.run([py, os.path.join(ROOT, "tools", "local_worker.py"), fh.name], check=True)
    finally:
        os.unlink(fh.name)


def synth_eleven(jobs, a):
    env = load_env()
    key, vid = env.get("ELEVENLABS_API_KEY"), a.voice or env.get("ELEVEN_VOICE_ID")
    if not key or not vid:
        raise SystemExit("eleven: put ELEVENLABS_API_KEY=... and ELEVEN_VOICE_ID=... in .env (git-ignored), or pass --voice <voice id>")
    chars = 0
    for j in jobs:
        body = {"text": j["text"], "model_id": env.get("ELEVEN_MODEL", "eleven_multilingual_v2"), "language_code": j["lang"],
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.8, "style": 0.2, "speed": min(1.2, max(0.7, a.speed or 1.0))}}
        req = urllib.request.Request(
            f"https://api.elevenlabs.io/v1/text-to-speech/{vid}?output_format=mp3_44100_128",
            data=json.dumps(body).encode(), headers={"xi-api-key": key, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(j["raw"], "wb") as out:
            out.write(resp.read())
        chars += len(j["text"])
    print(f"eleven: {chars} characters sent")


PROVIDERS = {"say": (synth_say, ".aiff"), "kokoro": (synth_local, ".wav"), "supertonic": (synth_local, ".wav"), "eleven": (synth_eleven, ".mp3")}


# ---------- text outputs ----------
def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_text_outputs(data, scenes):
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    offset, n, srt, chapters = 0.0, 0, [], []
    for i, sc in enumerate(data["scenes"]):
        t = scenes[sc["id"]]
        if i == 0 or sc.get("chapter"):
            m = int(offset)
            chapters.append(f"{m // 60}:{m % 60:02d} {sc.get('chapter') or data['title']}")
        for caps in t["caps"]:
            for a, b, text in caps:
                n += 1
                srt.append(f"{n}\n{srt_time(offset + a)} --> {srt_time(offset + b)}\n{text}\n")
        offset += -(-t["duration"] * FPS // 1) / FPS   # scenes are rounded up to whole frames
    with open(os.path.join(ROOT, "out", data["id"] + ".srt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(srt))
    with open(os.path.join(ROOT, "out", data["id"] + ".chapters.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(chapters) + "\n")
    return offset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default=os.environ.get("VOICE_PROVIDER", "estimate"), choices=["estimate", *PROVIDERS])
    ap.add_argument("--voice", help="say: voice name. kokoro: e.g. af_heart. supertonic: F1..F5, M1..M5. eleven: voice id")
    ap.add_argument("--speed", type=float, help="1.0 = the voice's normal pace (local voices default to 0.95)")
    ap.add_argument("--only", nargs="*", default=[], help="rebuild only these scene ids")
    ap.add_argument("--force", action="store_true", help="ignore the line cache")
    a = ap.parse_args()

    data = load_script()
    lang = data.get("lang", "en")
    with open(os.path.join(ROOT, "lexicon.json"), encoding="utf-8") as fh:
        lexicon = json.load(fh)
    if a.provider == "eleven" and data.get("public") is not True:
        raise SystemExit('eleven sends the narration to a hosted service. Set "public": true in script.json only if every '
                         "line may leave this machine; otherwise use say, kokoro or supertonic.")
    audio = a.provider != "estimate"
    if audio and not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found (needed to trim and level the voice)")

    tpath = os.path.join(ROOT, "src", "generated", "timings.json")
    old = json.load(open(tpath, encoding="utf-8")) if os.path.exists(tpath) else None
    if a.only and (not old or old["meta"]["provider"] != a.provider):
        raise SystemExit("--only needs existing timings from the same provider; run once without --only")
    unknown = set(a.only) - {s["id"] for s in data["scenes"]}
    if unknown:
        raise SystemExit(f"--only: unknown scene ids {sorted(unknown)}")
    todo = [s for s in data["scenes"] if not a.only or s["id"] in a.only]

    # 1. synthesise the lines that are not in the cache
    cache = os.path.join(ROOT, "audio")
    jobs, wav_of, index = [], {}, []
    if audio:
        os.makedirs(cache, exist_ok=True)
        fn, ext = PROVIDERS[a.provider]
        for sc in todo:
            for i, ln in enumerate(sc["say"]):
                if not ln.get("text"):
                    continue
                llang = ln.get("lang", lang)
                text = spoken(ln, llang, lexicon)
                key = hashlib.sha1(f"{a.provider}|{a.voice}|{a.speed}|{llang}|{text}".encode()).hexdigest()[:16]
                path = os.path.join(cache, key + ".wav")
                wav_of[(sc["id"], i)] = path
                index.append({"scene": sc["id"], "line": i, "wav": os.path.relpath(path, ROOT), "text": ln["text"], "lang": llang})
                if (a.force or not os.path.exists(path)) and not any(j["out"] == path for j in jobs):
                    jobs.append({"text": text, "lang": llang, "out": path, "raw": os.path.join(cache, key + ".raw" + ext)})
        if jobs:
            print(f"{a.provider}: {len(jobs)} lines to synthesise", flush=True)
            fn(jobs, a)
            for j in jobs:
                normalize(j["raw"], j["out"])
                os.remove(j["raw"])
        if not a.only:
            with open(os.path.join(cache, "index.json"), "w", encoding="utf-8") as fh:
                json.dump(index, fh, indent=1, ensure_ascii=False)

    # 2. lay each scene out on a time line
    scenes = {}
    for sc in data["scenes"]:
        if sc not in todo:
            scenes[sc["id"]] = old["scenes"][sc["id"]]
            continue
        t, pcm, spans, caps = LEAD, [silence(LEAD)], [], []
        for i, ln in enumerate(sc["say"]):
            text = ln.get("text", "")
            if not text:                                   # a silent beat, e.g. think time
                dur, clip, gap = float(ln.get("pause", 2)), None, 0.0
            elif audio:
                clip = read_wav(wav_of[(sc["id"], i)])
                dur, gap = len(clip) / 2 / RATE, gap_after(text) + float(ln.get("pause", 0))
            else:
                dur, clip = max(1.2, len(text.split()) / WORDS_PER_SECOND), None
                gap = gap_after(text) + float(ln.get("pause", 0))
            spans.append([round(t, 3), round(t + dur, 3)])
            caps.append(caption_spans(text, t, t + dur) if text else [])
            pcm += [clip if clip is not None else silence(dur), silence(gap)]
            t += dur + gap
        hold = TAIL + float(sc.get("hold", 0))            # "hold": extra seconds on the last picture
        pcm.append(silence(hold))
        t += hold
        scenes[sc["id"]] = {"duration": round(t, 3), "lines": spans, "text": [ln.get("text", "") for ln in sc["say"]], "caps": caps}
        if audio:
            write_wav(os.path.join(ROOT, "public", "audio", sc["id"] + ".wav"), b"".join(pcm))
        print(f"  {sc['id']:<18} {t:6.1f} s", flush=True)

    total = write_text_outputs(data, scenes)
    pad_path = os.path.join(ROOT, "public", "audio", "pad.wav")
    pad = audio and os.path.exists(pad_path)
    if pad:
        with wave.open(pad_path, "rb") as w:
            if w.getnframes() / w.getframerate() < total:
                print("  note: public/audio/pad.wav is shorter than the film; run tools/pad.py again")
    meta = {"id": data["id"], "title": data["title"], "lang": lang, "provider": a.provider, "audio": audio, "pad": pad}
    os.makedirs(os.path.dirname(tpath), exist_ok=True)
    with open(tpath, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "scenes": scenes}, fh, indent=1, ensure_ascii=False)
    print(f"DONE {data['id']}: {total:.1f} s ({int(total) // 60}:{int(total) % 60:02d}), provider {a.provider}"
          + ("" if audio else " (no audio; pick a voice provider before the final render)"))


if __name__ == "__main__":
    sys.exit(main())
