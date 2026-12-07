import React from "react";
import { AbsoluteFill, useCurrentFrame, useVideoConfig } from "remotion";
import { W, H, rng, clamp01, eio } from "./kit";

const hex = (c: string) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
export const mix = (a: string, b: string, t: number) => {
  const x = hex(a), y = hex(b);
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")})`;
};

const r = rng(47);
const STARS = Array.from({ length: 60 }, () => ({ x: r() * W, y: r() * H * 0.8, s: 1 + r() * 2, ph: r() * 6 }));

/**
 * One background for the whole film that changes slowly from start to end (here: night toward dawn).
 * Give each film its own: it is the quiet through-line that makes the scenes feel like one piece.
 * `progress` (0..1) is passed for single-scene previews; in the full film it follows the frame.
 */
export const Background: React.FC<{ progress?: number }> = ({ progress }) => {
  const f = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  const k = eio(progress ?? clamp01(f / durationInFrames));
  return (
    <AbsoluteFill style={{ background: `linear-gradient(180deg, ${mix("#060914", "#141a3a", k)} 0%, ${mix("#0b1022", "#2c2a52", k)} 65%, ${mix("#101428", "#8a5a5e", k)} 100%)` }}>
      <svg width={W} height={H} style={{ position: "absolute", inset: 0 }}>
        {STARS.map((s, i) => (
          <circle key={i} cx={s.x} cy={s.y} r={s.s} fill="#dfe8ff" opacity={(0.2 + 0.3 * (0.5 + 0.5 * Math.sin(f / 50 + s.ph))) * (1 - 0.6 * k)} />
        ))}
      </svg>
    </AbsoluteFill>
  );
};
