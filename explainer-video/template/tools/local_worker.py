"""Local voices. Run by build.py with $VOICE_PY (a voice-agent environment: numpy, soundfile,
offline_voice_agent for Kokoro, supertonic for Supertonic). Not standard library.

  $VOICE_PY tools/local_worker.py jobs.json   # {"engine", "voice", "speed", "jobs": [{"text", "lang", "raw"}]}
"""
import json
import sys

import numpy as np
import soundfile as sf

spec = json.load(open(sys.argv[1]))
if spec["engine"] == "kokoro":
    from offline_voice_agent.models import KokoroSynthesizer
    syn = KokoroSynthesizer(voice=spec["voice"])
    sr = 24000

    def speak(text, lang):
        parts = list(syn.model.generate(text=text, voice=syn.voice, speed=spec["speed"], lang_code="a"))
        return np.concatenate([np.asarray(p.audio) for p in parts])
else:
    from supertonic import TTS
    tts = TTS(auto_download=True)
    style = tts.get_voice_style(voice_name=spec["voice"])
    sr = int(tts.sample_rate)

    def speak(text, lang):
        wav, _ = tts.synthesize(text, voice_style=style, lang=lang, speed=spec["speed"], total_steps=10)
        return np.asarray(wav)

for job in spec["jobs"]:  # one line at a time keeps memory flat
    audio = speak(job["text"], job["lang"]).astype(np.float32).squeeze()
    sf.write(job["raw"], audio, sr, subtype="PCM_16")
    print(spec["engine"], round(len(audio) / sr, 2), "s", job["text"][:60], flush=True)
