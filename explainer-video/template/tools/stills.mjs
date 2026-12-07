// Review stills: one PNG per narration line, taken late in the line (after its reveals).
//   node tools/stills.mjs [scene-id ...] [--both] [--scale 0.5]
// --both adds a second still early in each line (to check what is on screen as the line starts).
// Output: out/stills/<nn>-<scene>-l<line>[a|b].png
import { bundle } from "@remotion/bundler";
import { renderStill, selectComposition } from "@remotion/renderer";
import fs from "fs";

const args = process.argv.slice(2);
const both = args.includes("--both");
const si = args.indexOf("--scale");
const scale = si >= 0 ? Number(args[si + 1]) : 0.5;
const only = args.filter((x, i) => !x.startsWith("--") && !(si >= 0 && i === si + 1));
const T = JSON.parse(fs.readFileSync("src/generated/timings.json", "utf8")).scenes;
fs.mkdirSync("out/stills", { recursive: true });
const serveUrl = await bundle({ entryPoint: "src/index.ts" });
for (const [n, id] of Object.keys(T).entries()) {
  if (only.length && !only.includes(id)) continue;
  for (const f of fs.readdirSync("out/stills")) if (f.includes(`-${id}-l`)) fs.unlinkSync(`out/stills/${f}`);
  const composition = await selectComposition({ serveUrl, id: `s-${id}` });
  for (const [i, [a, b]] of T[id].lines.entries()) {
    for (const [tag, at] of both ? [["a", 0.25], ["b", 0.9]] : [["", 0.9]]) {
      const frame = Math.min(composition.durationInFrames - 1, Math.round((a + (b - a) * at) * 30));
      const output = `out/stills/${String(n + 1).padStart(2, "0")}-${id}-l${i}${tag}.png`;
      await renderStill({ composition, serveUrl, output, frame, imageFormat: "png", scale });
      console.log(output);
    }
  }
}
