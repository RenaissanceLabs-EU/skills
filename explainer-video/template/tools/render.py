#!/usr/bin/env python3
"""Render the film to out/<id>.mp4 (1080p H.264) behind a memory guard.

  python3 tools/render.py [--scene SCENE] [--concurrency 4] [--crf 18]
                          [--min-free 25] [--kill-below 12] [--force]

Safety (an unguarded render once froze the author's laptop):
  - refuses to start if another "remotion render" is running, or free memory is under --min-free %
  - concurrency above 6 needs --force
  - a watchdog checks free memory every 10 s and kills the render under --kill-below %
Refuses stale timings (script.json edited after build.py). Standard library only.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def free_percent():
    """System free memory in percent (macOS memory_pressure, Linux /proc/meminfo). None if unknown."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"free percentage:\s*(\d+)%", out)
        if m:
            return int(m.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        info = dict(re.findall(r"(\w+):\s+(\d+)", open("/proc/meminfo").read()))
        return int(100 * int(info["MemAvailable"]) / int(info["MemTotal"]))
    except (OSError, KeyError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", help="render one scene only (out/<id>--<scene>.mp4)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--min-free", type=int, default=25)
    ap.add_argument("--kill-below", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="skip the stale-timings and concurrency limits (never the memory checks)")
    a = ap.parse_args()
    os.chdir(ROOT)

    tpath = os.path.join("src", "generated", "timings.json")
    if not os.path.exists(tpath):
        raise SystemExit("No timings. Run: python3 tools/build.py --provider <estimate|say|kokoro|supertonic|eleven>")
    timing = json.load(open(tpath, encoding="utf-8"))
    meta = timing["meta"]
    script_ids = [s["id"] for s in json.load(open("script.json", encoding="utf-8"))["scenes"]]
    stale = os.path.getmtime("script.json") > os.path.getmtime(tpath) or list(timing["scenes"]) != script_ids
    if stale and not a.force:
        raise SystemExit("script.json changed after the timings were built. Run tools/build.py again (or --force).")
    if a.scene and a.scene not in timing["scenes"]:
        raise SystemExit(f"unknown scene {a.scene}; scenes: {', '.join(timing['scenes'])}")
    if a.concurrency > 6 and not a.force:
        raise SystemExit("concurrency above 6 needs --force; ask the user first")
    if subprocess.run(["pgrep", "-f", "remotion render"], capture_output=True).returncode == 0:
        raise SystemExit("Another remotion render is running. One render at a time.")
    free = free_percent()
    if free is not None and free < a.min_free:
        raise SystemExit(f"Only {free}% memory free (need {a.min_free}%). Close something or wait; do not render now.")

    comp = f"s-{a.scene}" if a.scene else "Film"
    out = os.path.join("out", f"{meta['id']}--{a.scene}.mp4" if a.scene else f"{meta['id']}.mp4")
    os.makedirs("out", exist_ok=True)
    cmd = ["npx", "remotion", "render", "src/index.ts", comp, out, "--codec=h264", f"--crf={a.crf}", f"--concurrency={a.concurrency}"]
    print(f"free memory {free}%  provider {meta['provider']}  audio {meta['audio']}\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, start_new_session=True)
    killed = {"at": None}

    def watchdog():
        log = open(os.path.join("out", "render_guard.log"), "a")
        while proc.poll() is None:
            f = free_percent()
            log.write(f"{time.strftime('%H:%M:%S')} free={f}\n")
            log.flush()
            if f is not None and f < a.kill_below:
                killed["at"] = f
                log.write("KILLED\n")
                log.flush()
                os.killpg(proc.pid, signal.SIGKILL)
                return
            time.sleep(10)

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        os.killpg(proc.pid, signal.SIGKILL)
        raise
    if killed["at"] is not None:
        raise SystemExit(f"Render killed by the memory guard at {killed['at']}% free. Lower --concurrency or free memory.")
    if code:
        raise SystemExit(f"remotion render failed with exit code {code}")
    summary = {"output": out, "render_seconds": round(time.time() - t0, 1), "provider": meta["provider"], "audio": meta["audio"], "pad": meta["pad"]}
    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size", "-of", "json", out],
                               capture_output=True, text=True, timeout=30)
        fmt = json.loads(probe.stdout)["format"]
        summary.update(video_seconds=round(float(fmt["duration"]), 1), megabytes=round(int(fmt["size"]) / 1e6, 1))
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
        pass
    if not meta["audio"]:
        summary["note"] = "silent draft: timings came from the estimate provider"
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
