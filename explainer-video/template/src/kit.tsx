import React, { createContext, useContext } from "react";
import { AbsoluteFill, Audio, staticFile, useCurrentFrame } from "remotion";
import timings from "./generated/timings.json";

export const FPS = 30;
export const W = 1920;
export const H = 1080;
/** Keep scene content above this line: the band below belongs to captions. */
export const SAFE_BOTTOM = 900;

export const C = {
  bg: "#0a0b1e",
  bg2: "#171436",
  text: "#f7f3ee",
  muted: "#a29fb8",
  line: "rgba(190,180,210,.28)",
  gold: "#ffcf8a",
  teal: "#7fd6d0",
  coral: "#ff8f9c",
  violet: "#a99bff",
  sky: "#8cc4ff",
  green: "#9fe0a8",
  lav: "#b9b0d8",
};
export const serif = "'Iowan Old Style', Georgia, 'Times New Roman', serif";
export const sans = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', sans-serif";
export const mono = "ui-monospace, 'SF Mono', Menlo, monospace";

export const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
export const eo = (x: number) => 1 - Math.pow(1 - clamp01(x), 3);
export const eio = (x: number) => {
  x = clamp01(x);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
};
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** Seeded random numbers: the same picture on every render. Never use Math.random() in a scene. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Cap = [number, number, string];
type SceneT = { duration: number; lines: number[][]; text: string[]; caps: Cap[][] };
type Meta = { id: string; title: string; lang: string; provider: string; audio: boolean; pad: boolean };
const DATA = timings as unknown as { meta: Meta; scenes: Record<string, SceneT> };
export const META = DATA.meta;
export const TIM = DATA.scenes;
export const SCENE_IDS = Object.keys(TIM);
export const sceneFrames = (id: string) => Math.ceil(TIM[id].duration * FPS);

type Ctx = { id: string; starts: number[]; ends: number[]; dur: number };
const SceneCtx = createContext<Ctx>({ id: "", starts: [0], ends: [1], dur: 1 });

/** Scene-local clock and narration cues. Line numbers count from 0 and include silent pause lines. */
export function useScene() {
  const f = useCurrentFrame();
  const c = useContext(SceneCtx);
  let active = -1;
  c.starts.forEach((s, i) => { if (f >= s - 3) active = i; });
  return {
    f, active, dur: c.dur,
    /** the narration text of line i (for on-screen text that should follow the script) */
    text: (i: number) => TIM[c.id].text[i] ?? "",
    /** frames since line i began (negative before it) */
    at: (i: number) => f - c.starts[i],
    /** 0..1 eased progress, starting `off` frames after line i begins, lasting `d` frames */
    p: (i: number, d = 20, off = 0) => eo((f - c.starts[i] - off) / d),
    /** 0..1 linear position inside line i: use it to cue something on a word (`frac(2) > 0.6`) */
    frac: (i: number) => clamp01((f - c.starts[i]) / Math.max(1, c.ends[i] - c.starts[i])),
    start: (i: number) => c.starts[i],
    len: (i: number) => c.ends[i] - c.starts[i],
  };
}

/** Fades and slides its children in when narration line `line` begins (+ `off` frames). */
export const Reveal: React.FC<{
  line: number; off?: number; dur?: number; y?: number; x?: number; s?: number;
  style?: React.CSSProperties; children?: React.ReactNode;
}> = ({ line, off = 0, dur = 22, y = 28, x = 0, s = 1, style, children }) => {
  const { p } = useScene();
  const v = p(line, dur, off);
  return (
    <div style={{ opacity: v, transform: `translate(${x * (1 - v)}px, ${y * (1 - v)}px) scale(${lerp(s, 1, v)})`, ...style }}>
      {children}
    </div>
  );
};

/** Visible while narration is within lines [from..to]; cross-fades at the edges. One Phase = one "shot". */
export const Phase: React.FC<{ from: number; to: number; fade?: number; children?: React.ReactNode; style?: React.CSSProperties }> = ({
  from, to, fade = 14, children, style,
}) => {
  const { f } = useScene();
  const c = useContext(SceneCtx);
  const s = c.starts[from] - 6;
  const e = to + 1 < c.starts.length ? c.starts[to + 1] - 6 : 1e9;
  if (f < s - 1 || f > e + fade) return null;
  const o = clamp01((f - s) / fade) * clamp01((e + fade - f) / fade);
  return <AbsoluteFill style={{ opacity: o, ...style }}>{children}</AbsoluteFill>;
};

/** Words that appear one after another from the start of a narration line. */
export const Words: React.FC<{
  text: string; line: number; stagger?: number; size: number; color?: string; font?: string; weight?: number;
  hi?: string[]; hiColor?: string; align?: "left" | "center"; lh?: number; off?: number;
}> = ({ text, line, stagger = 4, size, color = C.text, font = serif, weight = 400, hi = [], hiColor = C.gold, align = "center", lh = 1.18, off = 0 }) => {
  const { at } = useScene();
  const key = (w: string) => w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  return (
    <div style={{ fontFamily: font, fontSize: size, fontWeight: weight, color, textAlign: align, lineHeight: lh, letterSpacing: "-0.02em" }}>
      {text.split(" ").map((w, k) => {
        const v = eo((at(line) - off - k * stagger) / 16);
        return (
          <span key={k} style={{ display: "inline-block", opacity: v, transform: `translateY(${(1 - v) * 22}px)`, marginRight: "0.28em", color: hi.includes(key(w)) ? hiColor : color }}>
            {w}
          </span>
        );
      })}
    </div>
  );
};

export const Kicker: React.FC<{ children: React.ReactNode; color?: string; style?: React.CSSProperties }> = ({ children, color = C.lav, style }) => (
  <div style={{ fontFamily: sans, fontSize: 24, letterSpacing: "0.22em", textTransform: "uppercase", color, fontWeight: 600, ...style }}>{children}</div>
);

/** Centered column that stays above the caption band. */
export const Stage: React.FC<{ children?: React.ReactNode; width?: number; style?: React.CSSProperties }> = ({ children, width = 1500, style }) => (
  <div style={{ position: "absolute", left: 0, right: 0, top: 0, height: SAFE_BOTTOM, display: "flex", alignItems: "center", justifyContent: "center" }}>
    <div style={{ width, display: "flex", flexDirection: "column", alignItems: "center", ...style }}>{children}</div>
  </div>
);

const Caption: React.FC = () => {
  const f = useCurrentFrame();
  const c = useContext(SceneCtx);
  const t = f / FPS;
  const cap = TIM[c.id].caps.flat().find(([a, b]) => t >= a - 0.07 && t <= b + 0.3);
  if (!cap) return null;
  const o = clamp01((t - cap[0] + 0.07) / 0.25) * clamp01((cap[1] + 0.3 - t) / 0.25);
  return (
    <div style={{ position: "absolute", left: 0, right: 0, bottom: 58, display: "flex", justifyContent: "center", opacity: o, zIndex: 50 }}>
      <div style={{
        fontFamily: sans, fontSize: 34, lineHeight: 1.35, color: "#fff", textAlign: "center", maxWidth: 1440,
        padding: "10px 26px", borderRadius: 14, background: "rgba(5,8,18,0.62)", textShadow: "0 2px 12px rgba(0,0,0,.5)",
      }}>{cap[2]}</div>
    </div>
  );
};

const SceneShell: React.FC<{ id: string; children?: React.ReactNode }> = ({ id, children }) => {
  const f = useCurrentFrame();
  const t = TIM[id];
  const dur = sceneFrames(id);
  const ctx: Ctx = { id, starts: t.lines.map((l) => Math.round(l[0] * FPS)), ends: t.lines.map((l) => Math.round(l[1] * FPS)), dur };
  const o = clamp01(f / 12) * clamp01((dur - f) / 12);
  return (
    <SceneCtx.Provider value={ctx}>
      <AbsoluteFill style={{ opacity: o }}>{children}</AbsoluteFill>
      <Caption />
      {META.audio && <Audio src={staticFile(`audio/${id}.wav`)} />}
    </SceneCtx.Provider>
  );
};

/** Wrap a scene body so useScene() runs inside the timing context. Every scene is exported through this. */
export const withScene = (id: string, Inner: React.FC): React.FC => () => (
  <SceneShell id={id}><Inner /></SceneShell>
);

/** Stand-in for a scene that has no picture yet: shows each narration line as large text. */
const PlainInner: React.FC = () => {
  const { text } = useScene();
  const c = useContext(SceneCtx);
  return (
    <>
      {c.starts.map((_, i) => text(i) ? (
        <Phase key={i} from={i} to={i}>
          <Stage width={1400}><Words text={text(i)} line={i} size={text(i).length > 110 ? 54 : 68} stagger={2} /></Stage>
        </Phase>
      ) : null)}
    </>
  );
};
export const plainScene = (id: string) => withScene(id, PlainInner);
