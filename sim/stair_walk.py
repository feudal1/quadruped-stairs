"""Low solid-stair blind-climb search and video recording for the real quadruped.

Extends the flat creep/IK controller (flat_walk.py / quad_direct.py) onto solid
stairs. No perception and no RL: the crawl controller already adapts body height
to the median stance-foot height and probes terrain box tops for footholds, so
the open question is whether tuned gait parameters (lift, speed, body height,
duty) can clear low steps blind.

Stairs ascend toward world -Y, the controller's forward direction at zero yaw.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np

from quad_direct import QuadSim, load_robot, CONTROLLER_REVISION
from flat_walk import (BASELINE, LOW, HIGH, PARAM_NAMES, gait_dict, yaw_from_quat,
                       save_json, load_policy, camera_for)

ROOT = Path(__file__).resolve().parent


def stairs_terrain(rise=.08, tread=.20, count=5, width=1.2, first_riser_y=-.5,
                   plateau=1.5):
    """Solid boxes ascending toward -Y. First riser face at y=first_riser_y."""
    boxes = []
    for i in range(count):
        y_far = first_riser_y - (i + 1) * tread
        y_near = first_riser_y - i * tread
        top = (i + 1) * rise
        boxes.append({'min': [-width / 2, y_far, -.05], 'max': [width / 2, y_near, top]})
    # top plateau so the robot can finish walking instead of stepping into void
    y_top = first_riser_y - count * tread
    boxes.append({'min': [-width / 2, y_top - plateau, -.05],
                  'max': [width / 2, y_top, count * rise]})
    return boxes


def make_sim(params, terrain, start=(0, 0, 0), probe_ahead=.12):
    robot = copy.deepcopy(load_robot())
    robot['gait'].update(gait_dict(params))
    robot['gait']['probeAheadM'] = probe_ahead
    return QuadSim(robot=robot, terrain=terrain, start=start)


def walk_step(sim, speed, dt, target_yaw=0., yaw_gain=2.5):
    """Step with heading hold: convert yaw error into a corrective yaw-rate
    command. Without this the body-relative walk command lets contact
    disturbances rotate the robot away from the stairs (observed in videos)."""
    yaw = yaw_from_quat(sim.data.qpos[3:7])
    error = (target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
    rate = float(np.clip(yaw_gain * error, -sim.gait['yawRps'], sim.gait['yawRps']))
    return sim.step(dt, walk=[speed, 0., rate])


def evaluate(params, seconds=14., rise=.08, tread=.20, count=5):
    params = np.clip(np.asarray(params, dtype=float), LOW, HIGH)
    terrain = stairs_terrain(rise=rise, tread=tread, count=count)
    sim = make_sim(params, terrain)
    gait = sim.gait
    speed = float(gait['speedMps'])
    for _ in range(5):
        sim.step(.1)
    start = sim.data.qpos[:3].copy()
    start_yaw = yaw_from_quat(sim.data.qpos[3:7])
    top_height = count * rise
    samples = 0
    support_sum = 0.
    min_support = 4
    flight_samples = 0
    while sim.time < seconds and not sim.fallen:
        state = walk_step(sim, speed, .05)
        contacts = np.asarray(state['contactForces'], dtype=float)
        support = int(np.sum(contacts > 1.))
        support_sum += support / 4.
        min_support = min(min_support, support)
        flight_samples += int(support == 0)
        samples += 1
    end = sim.data.qpos[:3].copy()
    yaw = yaw_from_quat(sim.data.qpos[3:7]) - start_yaw
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    displacement = end - start
    progress = -float(displacement[1])
    climb = float(end[2] - start[2])
    lateral = abs(float(displacement[0]))
    duration = max(.01, min(float(seconds), sim.time))
    support_fraction = support_sum / max(1, samples)
    flight_fraction = flight_samples / max(1, samples)
    climbed_all = climb > top_height - .5 * rise and end[1] < -(.5 + count * tread)
    # Climbing height dominates the score; progress, straightness and support
    # quality follow. A fall anywhere zeroes most of the value.
    score = (2.0 * min(climb, top_height)
             + .3 * min(progress, .5 + count * tread + .5)
             - 1.8 * lateral
             - .7 * abs(yaw)
             - 1.0 * flight_fraction
             - 1.5 * max(0., .5 - support_fraction)
             - (2. if sim.fallen else 0.))
    success = (not sim.fallen and climbed_all and lateral < .12 and abs(yaw) < .3)
    return float(score), {
        'climbM': round(climb, 3),
        'topHeightM': round(top_height, 3),
        'progressM': round(progress, 3),
        'actualSpeedMps': round(progress / duration, 3),
        'lateralM': round(lateral, 3),
        'yawRad': round(yaw, 3),
        'supportFraction': round(support_fraction, 3),
        'minSupport': int(min_support),
        'flightFraction': round(flight_fraction, 3),
        'durationS': round(duration, 2),
        'fallen': bool(sim.fallen),
        'climbedAll': bool(climbed_all),
        'success': bool(success),
        'riseM': rise, 'treadM': tread, 'steps': count,
    }


def _evaluate_worker(args):
    params, seconds, rise, tread, count = args
    score, info = evaluate(params, seconds, rise, tread, count)
    return score, list(np.asarray(params, dtype=float)), info


def train(args):
    rng = np.random.default_rng(args.seed)
    mean = BASELINE.copy()
    scale = np.array([.14, .035, .012, .018, .05, .01])
    history = []
    best_score, best_info = evaluate(mean, args.seconds, args.rise, args.tread, args.steps)
    best_params = mean.copy()
    history.append({'generation': 0, 'parameters': mean.tolist(), 'score': best_score, **best_info})
    print(f'baseline: score={best_score:.3f} {best_info}')
    for generation in range(1, args.generations + 1):
        candidates = np.clip(mean + rng.normal(0, scale, (args.population, len(mean))), LOW, HIGH)
        jobs = [(candidate, args.seconds, args.rise, args.tread, args.steps) for candidate in candidates]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_evaluate_worker, jobs))
        else:
            rows = [_evaluate_worker(job) for job in jobs]
        rows.sort(reverse=True, key=lambda row: row[0])
        elite = rows[:max(2, args.population // 4)]
        chosen = np.array([row[1] for row in elite], dtype=float)
        mean = chosen.mean(axis=0)
        scale = np.maximum(chosen.std(axis=0) * .75, scale * .35)
        score, params, info = rows[0]
        if score > best_score:
            best_score, best_params, best_info = score, np.array(params), info
        history.append({'generation': generation, 'parameters': params, 'score': score, **info})
        print(f'generation {generation}/{args.generations}: best_score={score:.3f} '
              f'climb={info["climbM"]}m progress={info["progressM"]}m fallen={info["fallen"]}')
    final_score, final_info = evaluate(best_params, args.seconds, args.rise, args.tread, args.steps)
    result = {
        'score': round(float(final_score), 4),
        'parameters': [round(float(x), 8) for x in best_params],
        'gait': gait_dict(best_params),
        'seconds': float(args.seconds),
        'terrain': {'type': 'solid-stairs', 'riseM': args.rise, 'treadM': args.tread,
                    'steps': args.steps, 'widthM': 1.2, 'firstRiserY': -.5},
        'controller': 'creep-ik-blind-stairs',
        'controllerRevision': CONTROLLER_REVISION,
        'evaluation': final_info,
        'history': history,
        'caveat': 'Deterministic MuJoCo screening with terrain-aware foothold probing. '
                  'Real blind climbing cannot probe box tops; hardware validation required.',
        'status': 'complete',
    }
    save_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def record(args):
    payload, params = load_policy(args.policy)
    t = payload.get('terrain', {})
    terrain = stairs_terrain(rise=t.get('riseM', args.rise), tread=t.get('treadM', args.tread),
                             count=t.get('steps', args.steps))
    sim = make_sim(params, terrain)
    speed = float(sim.gait['speedMps'])
    writer = imageio_ffmpeg.write_frames(args.output, (args.width, args.height), fps=args.fps,
                                         codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                         output_params=['-crf', '18', '-movflags', '+faststart'])
    writer.send(None)
    renderer = mujoco.Renderer(sim.model, width=args.width, height=args.height)
    dt_frame = 1. / args.fps
    frames = int(round(args.seconds * args.fps))
    try:
        for frame in range(frames):
            walk_step(sim, speed, dt_frame)
            pos = sim.data.qpos[:3]
            if args.camera == 'fixed':
                cam = camera_for([0., -1.2, .3], azimuth=58, elevation=-18, distance=2.2)
            else:
                cam = camera_for(pos, azimuth=42, elevation=-24, distance=1.3)
            renderer.update_scene(sim.data, camera=cam)
            writer.send(np.ascontiguousarray(renderer.render()).tobytes())
            if sim.fallen:
                break
    finally:
        writer.close()
        renderer.close()
    state = sim.state()
    print(json.dumps({'video': str(Path(args.output)), 'position': state['position'],
                      'fallen': state['fallen'], 'contactForces': state['contactForces'],
                      'policy': payload.get('gait')}, indent=2, ensure_ascii=False))


def evaluate_command(args):
    payload, params = load_policy(args.policy)
    t = payload.get('terrain', {})
    score, info = evaluate(params, args.seconds,
                           t.get('riseM', args.rise), t.get('treadM', args.tread),
                           t.get('steps', args.steps))
    print(json.dumps({'score': round(score, 4), 'parameters': params.tolist(),
                      'evaluation': info, 'policy': str(Path(args.policy))},
                     indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name in ('train', 'record', 'evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--rise', type=float, default=.08)
        p.add_argument('--tread', type=float, default=.20)
        p.add_argument('--steps', type=int, default=5)
        if name == 'train':
            p.add_argument('--seconds', type=float, default=14.)
            p.add_argument('--generations', type=int, default=4)
            p.add_argument('--population', type=int, default=12)
            p.add_argument('--workers', type=int, default=6)
            p.add_argument('--seed', type=int, default=2029)
            p.add_argument('--output', default=str(ROOT / 'runs' / 'stair-creep-r1.json'))
            p.set_defaults(func=train)
        elif name == 'record':
            p.add_argument('--policy', required=True)
            p.add_argument('--output', required=True)
            p.add_argument('--seconds', type=float, default=14.)
            p.add_argument('--fps', type=int, default=30)
            p.add_argument('--width', type=int, default=640)
            p.add_argument('--height', type=int, default=352)
            p.add_argument('--camera', choices=('fixed', 'tracking'), default='tracking')
            p.set_defaults(func=record)
        else:
            p.add_argument('--policy', required=True)
            p.add_argument('--seconds', type=float, default=14.)
            p.set_defaults(func=evaluate_command)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()

