import React from "react";
import { AbsoluteFill, Audio, Composition, Sequence, staticFile } from "remotion";
import { FPS, W, H, C, META, SCENE_IDS, sceneFrames, plainScene } from "./kit";
import { Background } from "./Background";
import { SCENES } from "./scenes";

// Scene order comes from script.json (through the timings). A scene without a component in
// src/scenes.tsx gets a plain text stand-in, so a new script can be previewed at once.
const LIST: [string, React.FC][] = SCENE_IDS.map((id) => [id, SCENES[id] ?? plainScene(id)]);
const total = LIST.reduce((a, [id]) => a + sceneFrames(id), 0);
const starts: Record<string, number> = {};
LIST.reduce((t, [id]) => { starts[id] = t; return t + sceneFrames(id); }, 0);

const Film: React.FC = () => (
  <AbsoluteFill style={{ color: C.text }}>
    <Background />
    {LIST.map(([id, Comp]) => (
      <Sequence key={id} from={starts[id]} durationInFrames={sceneFrames(id)} name={id}><Comp /></Sequence>
    ))}
    {META.pad && <Audio src={staticFile("audio/pad.wav")} volume={0.1} />}
  </AbsoluteFill>
);

export const Root: React.FC = () => (
  <>
    <Composition id="Film" component={Film} durationInFrames={total} fps={FPS} width={W} height={H} />
    {LIST.map(([id, Comp]) => (
      <Composition
        key={id} id={`s-${id}`} durationInFrames={sceneFrames(id)} fps={FPS} width={W} height={H}
        component={() => (<AbsoluteFill style={{ color: C.text }}><Background progress={starts[id] / total} /><Comp /></AbsoluteFill>)}
      />
    ))}
  </>
);
