---
name: explainer-video
description: Make narrated explainer videos entirely in code, in English or Swedish. One script.json holds the narration; a voice (local Kokoro or Supertonic, macOS say, or ElevenLabs) reads it and writes the exact start and end of every sentence; React/SVG scenes in Remotion are cued from those timings and rendered to a captioned 1080p mp4 with .srt and chapters. Use when asked for an explainer, lesson, essay film or teaching video with voice-over and animated visuals, or to change the narration, voice or pictures of one made this way.
---

# Explainer video (`explainer-video`)

How Renaissance Labs makes its films: about thirty so far, from 4 to 18 minutes, on how language
models are trained, on psychology, and Swedish school lessons. Nothing is filmed and no video
editor is opened. The narration is a text file, a voice reads it, and every picture is a React
component that knows when each sentence starts. Change a sentence, build the voice again, and
the film moves to fit.

## Quickstart

```bash
python3 scripts/new_video.py ~/videos/my-film --id my-film --title "My film" --keep-demo
cd ~/videos/my-film && npm install
python3 tools/build.py                    # draft timings from word count, no audio yet
node tools/stills.mjs                     # one PNG per narration line in out/stills/
python3 tools/build.py --provider say     # draft voice (macOS), real timings
python3 tools/render.py                   # out/my-film.mp4, behind a memory guard
```

`--keep-demo` keeps a three-scene, 50-second film about this method as a worked example.
Without it you get a starter script whose scenes show as plain text until you draw them.
Add `--lang sv` for Swedish.

Requirements: Node 18+, Python 3.9+, ffmpeg. The Python tools use the standard library only.
The first still or render downloads Remotion's headless Chrome (about 85 MB). Local voices need
a [voice-agent](https://github.com/BirgerMoell/voice-agent) environment, see Voice.

## How it fits together

```text
script.json ──► tools/build.py (voice) ──► public/audio/<scene>.wav + src/generated/timings.json
                                                        │
src/scenes.tsx (one React component per scene) ◄────────┘  cued by narration line
        │
        ├─► tools/stills.mjs ──► out/stills/*.png     look before rendering
        └─► tools/render.py  ──► out/<id>.mp4, plus out/<id>.srt and out/<id>.chapters.txt
```

| File | What it is |
|---|---|
| `script.json` | The source: scenes in order, each with the lines the narrator says |
| `lexicon.json` | Pronunciation fixes per language (spoken text only, captions unchanged) |
| `tools/build.py` | Voice, per-line cache, timings, captions, chapters |
| `src/kit.tsx` | Timing hooks and building blocks: `useScene`, `Reveal`, `Phase`, `Words`, `Stage` |
| `src/scenes.tsx` | The pictures. One component per scene id |
| `src/Background.tsx` | One slow-changing background for the whole film |
| `tools/stills.mjs`, `tools/sheet.py` | Review stills and a contact sheet per scene |
| `tools/qa_stt.py` | Speech recognition listens to the voice and compares with the script |
| `tools/pad.py` | Optional quiet ambient pad under the narration |
| `tools/render.py` | Render with a memory guard |

## Workflow

### 1. Research first, in `research/DOSSIER.md`

Before any narration, write down what the film will claim and where each claim comes from.
Split it in two lists, as every earlier film does:

- **Verified**: findings checked against the source (paper abstract, documentation, model card),
  with author and year, and how strongly the film may state them ("tended to", "in one study").
- **Framing, not findings**: the film's own metaphors, illustrations and encouragement.

A number that is not in the dossier does not go in the narration. A chart that is not drawn from
data is labelled "schematic" or "illustrative" on screen.

### 2. Write the script for the ear

`script.json`:

```json
{
  "id": "my-film", "title": "My film", "lang": "en", "public": false,
  "scenes": [
    { "id": "hook", "chapter": "11:47 pm", "say": [
      "It is eleven forty seven at night. You are scrolling, half asleep.",
      { "text": "Envy is precise.", "say": "Envy is pre-cise.", "pause": 0.6 },
      { "text": "", "pause": 3 }
    ], "hold": 4 }
  ]
}
```

- A line is a string, or an object with `text` (also the caption), optional `say` (what is spoken
  instead), `pause` (extra seconds after it) and `lang` (a line in another language).
- An empty `text` with `pause` is a silent beat: think time, or room for a picture to land.
- `chapter` starts a chapter at that scene. `hold` keeps the last picture for extra seconds.
- `public` must be `true` before any hosted voice is allowed to see the text.
- Scene ids are lowercase with hyphens. They name the audio file and the component.

Writing rules that the films follow:

- **Open on a moment, not a greeting.** A time, a place, something the viewer has felt. No
  "in this video we will".
- **One idea per scene, 5 to 12 scenes.** A scene is 20 to 60 seconds. Most films are 6 to 13 minutes.
- **Short sentences, one fact each.** Each line is one breath, usually under 200 characters,
  because each line is also one caption and one cue for the picture.
- **Write numbers the way they are said** ("eleven forty seven", "nine billion"), and put the
  digits on screen.
- **Practical before academic.** Say what the viewer can do with it. One study, named plainly,
  is worth more than five cited in passing.
- **End on something to do or to remember**, then a short sources scene.
- Swedish films are written in Swedish from the start, not translated line by line.

### 3. Draft timings, then draw the scenes

`python3 tools/build.py` with no provider estimates line lengths from word count, so pictures
can be built before any voice exists. Then write one component per scene in `src/scenes.tsx`
and register it in `SCENES`. A scene that is not registered yet renders as plain text, so the
film is always watchable from start to end.

```tsx
const IdeaInner: React.FC = () => {
  const { p, frac, text } = useScene();
  return (
    <>
      <Phase from={0} to={1}>                        {/* on screen during lines 0 and 1 */}
        <Stage>
          <Words text={text(0)} line={0} size={76} />
          <Reveal line={1} off={12}><Kicker>appears 12 frames into line 1</Kicker></Reveal>
        </Stage>
      </Phase>
      <Phase from={2} to={2}>
        <svg width={W} height={900}><circle cx={960} cy={450} r={200 * p(2, 30)} fill={C.gold} /></svg>
      </Phase>
    </>
  );
};
export const SCENES = { idea: withScene("idea", IdeaInner) };
```

| From `useScene()` | Meaning |
|---|---|
| `p(i, d, off)` | 0 to 1, eased, starting `off` frames after line `i` begins and lasting `d` frames |
| `frac(i)` | 0 to 1, linear, across line `i`: cue something on a word with `frac(2) > 0.6` |
| `at(i)` | frames since line `i` began |
| `active` | index of the line being spoken |
| `text(i)` | the narration text of line `i`, for on-screen words that should match the voice |

Rules for pictures, each learned from a film that broke it:

- **Hooks need the scene wrapper.** Call `useScene()` only inside `withScene(id, Inner)`; outside it there is no timing context.
- **Cue by line, never by absolute frame.** A new voice changes every length; line cues survive.
- **A reveal offset must be shorter than its line.** `off` is in frames at 30 fps. If the line
  lasts 60 frames and `off` is 90, the element never shows. Line lengths are in `timings.json`.
- **Keep content above y = 900** (`SAFE_BOTTOM`, `Stage` does it for you). Captions own the band below.
- **Show less than the voice says.** A few large words, a diagram that builds, one number.
  Text under about 30 px is unreadable on a phone.
- **One background for the whole film** that changes slowly from first frame to last (night to
  dawn, an ember growing warmer). It is what makes ten scenes feel like one piece.
- **No `Math.random()`.** Use `rng(seed)` from the kit, or frames differ between render workers.
- **Draw with SVG and CSS.** No stock footage, no downloaded images, no logos you do not own.

Pronunciation goes in the script, not the picture: `say` for one line, `lexicon.json` for a
name or acronym that recurs.

### 4. Look at every scene

```bash
node tools/stills.mjs                # all scenes; add scene ids to redo only those
python3 tools/sheet.py hook          # out/stills/sheet-hook.png: the scene at a glance
npm run studio                       # live preview with sound; compositions Film and s-<scene>
```

Open the stills and actually look: text overflow, something under the caption band, an element
that never appeared, a scene that is empty for ten seconds. `--both` adds a still early in each
line to show what is on screen as the line begins.

### 5. Build the real voice, then listen with a machine

```bash
python3 tools/build.py --provider kokoro           # see Voice
$VOICE_PY tools/qa_stt.py                          # SAID / HEARD per line, lines under 80 % flagged
python3 tools/build.py --provider kokoro --only hook close    # after editing those scenes
```

Timings are rewritten from the real audio, so run the stills again for any scene with tight
cues. A low score from `qa_stt.py` means "listen to this line", not "this line is wrong": the
recogniser also trips on names and numbers. Fix with `say` or the lexicon. Supertonic differs
from run to run, so `--only <scene> --force` simply tries again.

Optional: `$VOICE_PY tools/pad.py`, then build again with the same provider, puts a very quiet
ambient chord under the whole film (volume 0.1). Delete `public/audio/pad.wav` to remove it.

### 6. Render and hand over

```bash
python3 tools/render.py                    # out/<id>.mp4
python3 tools/render.py --scene hook       # one scene as its own clip
```

Hand over the mp4, `out/<id>.srt` (captions are also burned in), `out/<id>.chapters.txt`, and
`research/YOUTUBE_DESCRIPTION.md`: two or three title options, a short description, the chapter
list, and the sources from the dossier. Chapters come from the narration timing; say so, and
check them against the final render before publishing.

## Voice

| Provider | Language | What it is | Use for |
|---|---|---|---|
| `estimate` | any | No audio; lengths from word count | Building scenes. Default |
| `say` | en, sv | macOS built-in voices (Samantha, Alva) | Drafts and reviews. Nothing to install |
| `kokoro` | en | Local Kokoro, voice `af_heart`, speed 0.95 | Final English narration. Used for nearly all English films |
| `supertonic` | sv, en | Local Supertonic, voices F1 to F5 and M1 to M5 | Swedish without a hosted service. Understandable, not natural |
| `eleven` | sv, en | ElevenLabs `eleven_multilingual_v2` | Final Swedish narration. Costs credits per character |

Local voices run through `$VOICE_PY`, the Python of a
[voice-agent](https://github.com/BirgerMoell/voice-agent) environment:

```bash
git clone https://github.com/BirgerMoell/voice-agent && cd voice-agent
python3.12 -m venv .venv && .venv/bin/pip install -e .          # brings Kokoro, Supertonic and Parakeet
.venv/bin/pip install soundfile numpy spacy && .venv/bin/python -m spacy download en_core_web_sm
export VOICE_PY=$PWD/.venv/bin/python
```

ElevenLabs reads `ELEVENLABS_API_KEY` and `ELEVEN_VOICE_ID` from a git-ignored `.env` in the
project. A Swedish lesson of five to six minutes is about 2,300 to 3,300 characters.

What we learned about Swedish:

- ElevenLabs with a native Swedish voice scored 94 to 99 % word match in speech recognition.
  Send the whole line in one request; the model handles a switch to English mid-sentence better
  than when single words are sent separately. English words inside Swedish sentences are still
  sometimes pronounced the Swedish way: listen to those lines.
- Supertonic stumbles on some words (*täljare* needed a lexicon entry). Run `qa_stt.py` every time.
- No machine voice has been checked by a person until a person has listened. Before a Swedish
  film is published, a native speaker listens to all of it.
- A human recording fits the same pipeline: the cache in `audio/` is one wav per line.

Every provider's output is trimmed of leading and trailing silence and levelled with ffmpeg
(`loudnorm`), so pauses come only from the script: 0.9 s before a scene's first line, 0.85 s
after a sentence, 0.4 s after a clause, 0.8 s at the end, plus any `pause` and `hold`.

## Rules

**Memory.** An unguarded render once froze the laptop it ran on. Use `tools/render.py`, not
`npx remotion render`:

- It refuses to start under 25 % free memory or while another render runs.
- Concurrency is 4 by default; up to 6 is allowed, more needs `--force` and the user's say-so.
- A watchdog checks every 10 seconds and kills the render under 12 % free (`out/render_guard.log`).
- One render at a time, in the background for anything over a couple of minutes. Kokoro,
  Supertonic and `qa_stt.py` each load a model: check free memory first and never run them
  during a render.

**Data.** Text sent to `eleven` leaves the machine, so `build.py` refuses it unless
`script.json` has `"public": true`. Never commit `.env`. Audio, `out/` and `node_modules/` stay
out of git (the template's `.gitignore` does this); the repository holds source only.

**Honesty.** Keep the counterweights the dossier found: replication caveats, modest effect
sizes, "this is not therapy". A film about people's inner lives is reviewed by someone
qualified before it is published.

**Publishing.** Rendering is local. Uploading anywhere is the user's decision; ask first.

## Lesson series instead of one film

For a series with a fixed look (school lessons, course modules), the same timing idea is driven
by data instead of hand-written scenes. That is how the Swedish curriculum lessons were made:

- Each lesson is a JSON file. A scene names a `visual` type (`title`, `cards`, `compare`,
  `table`, `quiz`, `checklist`, `equation` ...) and its fields; every line has a `step`, and each
  element of the visual appears when its step is reached. A new visual type is one React
  component plus one registry entry.
- Each segment renders as its own one-minute clip as well as part of the whole lesson, in 16:9
  and 9:16. Sizes are relative to the short side, and vertical captions sit above the bottom
  20 % that phone apps cover.
- Every clip has the same shape: a title card that says how long it is, a "your turn" question
  with silent think time and no score, a friendly ending. For students under pressure,
  predictable and calm matters more than clever.

This template does not ship that variant. Build it on the same `build.py` timings when a series
needs it; do not bend one-off films into a fixed set of visual types.

## Before saying it is done

- Every claim in the narration is in `research/DOSSIER.md` with its source, or listed as framing.
- `npm run typecheck` passes and stills for every scene were looked at after the last change.
- The final render used a real voice (its summary shows `"audio": true`), and `qa_stt.py` was
  run on it; flagged lines were listened to or fixed.
- One frame from the mp4 was checked: `ffmpeg -ss 30 -i out/<id>.mp4 -frames:v 1 out/frame.png`.
- The report says which voice was used, what a person has and has not reviewed, and where the files are.

## Status

Checked on macOS (Apple Silicon, Node 18.20, Python 3.9.6) on 2026-12-07: `new_video.py` with and
without `--keep-demo`, typecheck, stills and contact sheets, `build.py` with `estimate`, `say`
(English and Swedish), `kokoro` (English) and `supertonic` (Swedish), `pad.py`, `qa_stt.py`,
and a full render of the demo (50.8 s of 1080p video with sound in 31 s at concurrency 4).
Not run: the `eleven` provider in this template (only its refusal without `"public": true`;
the request code follows the Swedish lessons' builder), Linux, and Windows. Fonts are system
fonts (Iowan Old Style, San Francisco), so a render on another system will look different
until you choose fonts available there. There is no 9:16 output.
