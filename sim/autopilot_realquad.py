"""Physical-quadruped relay autopilot: same relay loop as autopilot_quadarm
but training the real robot geometry (--real-quad, quadruped.f3d.json).

One invocation of train_stair_morphology.py = one relay round (8 CEM
generations). Each round resumes the previous round's champion so the
search keeps compounding. Logs to runs/autopilot-quadreal.log.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
LOG = RUNS / "autopilot-quadreal.log"

ARGS = [
    "--step-levels", "1", "--tail-step-levels", "1", "--rise", ".10",
    "--leg-count", "4", "--real-quad", "--foothold-plan", "--touchdown-gate",
    "--hook-feet",
    "--mass-scale", "1.0", "--servo-kp", "60",
    "--leg-upper", ".110", "--leg-lower", ".220",
    "--contact-gait", "--no-level-gate",
    "--horizontal-scale", "1.0", "--pitch-limit", "1.5",
    "--progress-weight", "6", "--seconds", "300",
    "--generations", "8", "--population", "24",
    "--sigma-scale", "2.0", "--eval-seconds", "300",
    "--trials", "2", "--video-seconds", "300",
    "--video-fps", "10", "--video-width", "640", "--video-height", "368",
    "--video-views", "4",
    "--penetration-penalty", "100", "--link-penetration-penalty", "300",
    "--stuck-penalty", "0.05", "--pace-penalty", "0.05",
    "--launch-penalty", "50", "--contort-penalty", "0.3",
    "--air-penalty", "3.0", "--roll-penalty", "2.0", "--pitch-penalty", "2.0",
    "--workers", "8",
]

TARGET_CLIMB = 1.32
MAX_ROUNDS = 1600


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def latest_result():
    cands = sorted(RUNS.glob("quadreal-r*.json"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def reach_of(path):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        br = d.get("best_reach") or {}
        return br.get("peak_climb_m") or 0.0, d.get("score") or 0.0
    except Exception:
        return 0.0, 0.0


def main():
    resume = latest_result()
    if resume is None:
        resume = ROOT.parent / "seeds" / "quadreal-r1445.json"
        if not resume.exists():
            log("no quadreal result and no seeds/quadreal-r1445.json seed; nothing to resume")
            return
        log(f"quadreal cold start: seeding gait params from {resume.name}")
    rnd = 1
    m = re.search(r"quadreal-r(\d+)\.json$", resume.name)
    if m:
        rnd = int(m.group(1)) + 1
    while rnd <= MAX_ROUNDS:
        climb, score = reach_of(resume)
        log(f"quadreal r{rnd} launch: resume={resume.name} climb={climb} score={score}")
        if climb >= TARGET_CLIMB:
            log(f"CHAIN SUCCESS: climb={climb} >= {TARGET_CLIMB}")
            break
        out = RUNS / f"quadreal-r{rnd}.json"
        logf = RUNS / f"quadreal-r{rnd}-train.log"
        args = [sys.executable, "-u", "train_stair_morphology.py"] + ARGS + [
            "--seed", str(940000 + rnd),
            "--output", f"runs/quadreal-r{rnd}.json",
            "--resume", str(resume),
        ]
        env = dict(os.environ, HEXAPOD_FOOT_PRESS="0.001")
        attempts = 0
        while not out.exists() and attempts < 3:
            attempts += 1
            with logf.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(args, cwd=ROOT, stdout=lf,
                                        stderr=subprocess.STDOUT, env=env)
            proc.wait()
            if not out.exists() and attempts < 3:
                log(f"quadreal r{rnd} attempt {attempts} failed (exit={proc.returncode}); retrying")
                time.sleep(10)
        if not out.exists():
            log(f"quadreal r{rnd} produced no result after {attempts} attempts; stopping")
            break
        climb, score = reach_of(out)
        log(f"quadreal r{rnd} done: score={score} climb={climb}")
        resume = out
        rnd += 1
    log("autopilot-quadreal exit")


if __name__ == "__main__":
    main()




