import React from "react";
import { withScene, useScene, Phase, Reveal, Words, Kicker, Stage, C, W, sans, serif, mono, eo, lerp, clamp01 } from "./kit";

/*
 * One component per scene id in script.json. Three habits make a scene work:
 *   1. Phase from/to = a "shot": what is on screen during those narration lines.
 *   2. Reveal line/off = an element that enters when a line starts (off = frames later).
 *   3. useScene().p(i) / frac(i) = a 0..1 value for anything drawn by hand (SVG, bars, counters).
 * Big on-screen text is taken from the narration with text(i) where it should say the same thing,
 * and written by hand where the picture should say less than the voice.
 */

/* ---------- hook: two statements, one after the other ---------- */
const HookInner: React.FC = () => {
  const { text } = useScene();
  return (
    <>
      <Phase from={0} to={0}>
        <Stage><Words text={text(0)} line={0} size={76} stagger={3} /></Stage>
      </Phase>
      <Phase from={1} to={1}>
        <Stage>
          <Reveal line={1}><Kicker>How this video was made</Kicker></Reveal>
          <div style={{ height: 36 }} />
          <Words text={text(1)} line={1} size={96} hi={["code", "kod", "voice", "rösten"]} />
        </Stage>
      </Phase>
    </>
  );
};

/* ---------- pipeline: a diagram that builds up in step with the voice ---------- */
const STEPS: [string, string, string][] = [
  ["script.json", "every line the narrator says", C.gold],
  ["voice", "one wav per scene + timings", C.teal],
  ["scenes", "React + SVG, cued by line", C.violet],
  ["mp4", "1080p, sound mixed in", C.coral],
];
const BOX = 360, GAP = 80, X0 = (W - (4 * BOX + 3 * GAP)) / 2;

const PipelineInner: React.FC = () => {
  const { p, frac, active } = useScene();
  return (
    <>
      <Reveal line={0} style={{ position: "absolute", left: X0, top: 150 }}><Kicker>From text to film</Kicker></Reveal>
      {STEPS.map(([name, sub, col], i) => {
        const v = p(i, 24);
        const lit = active === i;
        return (
          <div key={name} style={{
            position: "absolute", left: X0 + i * (BOX + GAP), top: 330, width: BOX, height: 300, boxSizing: "border-box",
            opacity: v, transform: `translateY(${(1 - v) * 30}px)`, padding: "38px 32px", borderRadius: 30,
            background: "rgba(8,10,22,.62)", border: `2px solid ${col}${lit ? "ee" : "55"}`, boxShadow: lit ? `0 0 60px ${col}33` : "none",
          }}>
            <div style={{ fontFamily: mono, fontSize: 40, color: col }}>{name}</div>
            <div style={{ fontFamily: serif, fontSize: 34, lineHeight: 1.25, color: C.text, marginTop: 26 }}>{sub}</div>
          </div>
        );
      })}
      <svg width={W} height={900} style={{ position: "absolute", inset: 0 }}>
        {/* arrows grow into place just before the next box appears */}
        {[1, 2, 3].map((i) => {
          const v = eo(clamp01(frac(i) * 6));
          const x = X0 + i * (BOX + GAP) - GAP + 12;
          return <line key={i} x1={x} y1={480} x2={lerp(x, x + GAP - 24, v)} y2={480} stroke={C.lav} strokeWidth={5} strokeLinecap="round" opacity={v} />;
        })}
        {/* the timeline: one tick per sentence, the thing every picture is cued from */}
        {Array.from({ length: 28 }, (_, k) => {
          const v = p(1, 14, 20 + k * 3);
          return <rect key={k} x={X0 + k * 61} y={lerp(760, 760 - 20 - 40 * Math.abs(Math.sin(k * 1.7)), v)} width={36} height={lerp(0, 20 + 40 * Math.abs(Math.sin(k * 1.7)), v)} rx={6} fill={C.teal} opacity={0.55 * v} />;
        })}
      </svg>
      <Reveal line={2} off={10} style={{ position: "absolute", left: X0, top: 790, fontFamily: sans, fontSize: 30, color: C.muted }}>
        each bar = one sentence with an exact start and end
      </Reveal>
    </>
  );
};

/* ---------- close ---------- */
const CloseInner: React.FC = () => {
  const { text } = useScene();
  return (
    <>
      <Phase from={0} to={1}>
        <Stage><Words text={text(0)} line={0} size={72} stagger={3} /></Stage>
      </Phase>
      <Phase from={2} to={2}>
        <Stage><Words text={text(2)} line={2} size={120} color={C.gold} /></Stage>
      </Phase>
    </>
  );
};

/** scene id (from script.json) -> component. Ids missing here render as plain text. */
export const SCENES: Record<string, React.FC> = {
  hook: withScene("hook", HookInner),
  pipeline: withScene("pipeline", PipelineInner),
  close: withScene("close", CloseInner),
};
