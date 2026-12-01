"""Flat-ground creep-gait search and video recording for the real quadruped.

Unlike the open-loop sine controller in train_stairs.py, this uses the
velocity-commanded crawl controller from quad_direct.py: three-point support,
one swinging leg, inverse kinematics, actuator rate/delay/torque limits.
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

ROOT = Path(__file__).resolve().parent
BASELINE = np.array([1.1, .75, .045, .12, 1.0, .1995], dtype=float)  # period,duty,lift,speed,spread,height
LOW = np.array([.8, .66, .025, .06, .85, .17], dtype=float)
HIGH = np.array([1.6, .86, .07, .16, 1.15, .215], dtype=float)
PARAM_NAMES = ('periodS', 'duty', 'liftM', 'speedMps', 'spread', 'heightM')


def gait_dict(params):
    values = np.clip(np.asarray(params, dtype=float), LOW, HIGH)
    return dict(zip(PARAM_NAMES, values))


def make_sim(params):
    robot = copy.deepcopy(load_robot())
    robot['gait'].update(gait_dict(params))
    return QuadSim(robot=robot)


def yaw_from_quat(q):
    w, x, y, z = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def evaluate(params, seconds=8.):
    params = np.clip(np.asarray(params, dtype=float), LOW, HIGH)
    sim = make_sim(params)
    gait = sim.gait
    speed = float(gait['speedMps'])
    for _ in range(5):
        sim.step(.1)
    start = sim.data.qpos[:3].copy()
    start_yaw = yaw_from_quat(sim.data.qpos[3:7])
    samples = 0
    support_sum = 0.
    min_support = 4
    flight_samples = 0
    peak_force = 0.
    while sim.time < seconds and not sim.fallen:
        state = sim.step(.05, walk=[speed, 0., 0.])
        contacts = np.asarray(state['contactForces'], dtype=float)
        support = int(np.sum(contacts > 1.))
        support_sum += support/4.
        min_support = min(min_support, support)
        flight_samples += int(support == 0)
        peak_force = max(peak_force, float(np.max(np.abs(sim.data.actuator_force))))
        samples += 1
    end = sim.data.qpos[:3].copy()
    yaw = yaw_from_quat(sim.data.qpos[3:7])-start_yaw
    yaw = (yaw+math.pi)%(2*math.pi)-math.pi
    displacement = end-start
    progress = -float(displacement[1])  # controller forward is body/world -Y at zero yaw
    lateral = abs(float(displacement[0]))
    duration = max(.01, min(float(seconds), sim.time))
    support_fraction = support_sum/max(1, samples)
    flight_fraction = flight_samples/max(1, samples)
    expected = speed*float(seconds)
    # Progress is useful only if it remains a supported creep. Lateral drift,
    # yaw drift, support loss, flight and saturation-like peak torque are all
    # penalized so ballistic hopping cannot win the search.
    score = (progress
             - 1.8*lateral
             - .7*abs(yaw)
             - 1.5*flight_fraction
             - 2.0*max(0., .68-support_fraction)
             - (.8 if min_support == 0 else .3 if min_support == 1 else 0.)
             - (2. if sim.fallen else 0.))
    success = (not sim.fallen and progress > .38*expected and lateral < .12
               and abs(yaw) < .25 and flight_fraction <= .01 and min_support >= 2)
    return float(score), {
        'progressM': round(progress, 3),
        'expectedM': round(expected, 3),
        'actualSpeedMps': round(progress/duration, 3),
        'lateralM': round(lateral, 3),
        'yawRad': round(yaw, 3),
        'supportFraction': round(support_fraction, 3),
        'minSupport': int(min_support),
        'flightFraction': round(flight_fraction, 3),
        'peakActuatorForce': round(peak_force, 2),
        'durationS': round(duration, 2),
        'fallen': bool(sim.fallen),
        'success': bool(success),
    }


def _evaluate_worker(args):
    params, seconds = args
    score, info = evaluate(params, seconds)
    return score, list(np.asarray(params, dtype=float)), info


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


def train(args):
    rng = np.random.default_rng(args.seed)
    mean = BASELINE.copy()
    scale = np.array([.14, .035, .009, .018, .05, .008])
    history = []
    best_score, best_info = evaluate(mean, args.seconds)
    best_params = mean.copy()
    history.append({'generation': 0, 'parameters': mean.tolist(), 'score': best_score, **best_info})
    print(f'baseline: score={best_score:.3f} {best_info}')
    for generation in range(1, args.generations+1):
        candidates = np.clip(mean + rng.normal(0, scale, (args.population, len(mean))), LOW, HIGH)
        jobs = [(candidate, args.seconds) for candidate in candidates]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_evaluate_worker, jobs))
        else:
            rows = [_evaluate_worker(job) for job in jobs]
        rows.sort(reverse=True, key=lambda row: row[0])
        elite = rows[:max(2, args.population//4)]
        elite_params = np.array([row[1] for row in rows], dtype=float)
        chosen = np.array([row[1] for row in elite], dtype=float)
        mean = chosen.mean(axis=0)
        scale = np.maximum(chosen.std(axis=0)*.75, scale*.35)
        score, params, info = rows[0]
        if score > best_score:
            best_score, best_params, best_info = score, np.array(params), info
        history.append({'generation': generation, 'parameters': params, 'score': score, **info})
        print(f'generation {generation}/{args.generations}: best_score={score:.3f} progress={info["progressM"]}m support={info["supportFraction"]:.2f} flight={info["flightFraction"]:.2f}')
    final_score, final_info = evaluate(best_params, args.seconds)
    result = {
        'score': round(float(final_score), 4),
        'parameters': [round(float(x), 8) for x in best_params],
        'gait': gait_dict(best_params),
        'seconds': float(args.seconds),
        'controller': 'creep-ik',
        'controllerRevision': CONTROLLER_REVISION,
        'evaluation': final_info,
        'history': history,
        'caveat': 'Deterministic MuJoCo screening only. Hardware servo calibration, friction and continuous torque remain unvalidated.',
        'status': 'complete',
    }
    save_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def load_policy(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    return payload, np.asarray(payload['parameters'], dtype=float)


def camera_for(pos, azimuth, elevation, distance):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(pos[0]), float(pos[1]), max(.08, float(pos[2])-.03)]
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    return cam


def record(args):
    payload, params = load_policy(args.policy)
    sim = make_sim(params)
    speed = float(sim.gait['speedMps'])
    writer = imageio_ffmpeg.write_frames(args.output, (args.width, args.height), fps=args.fps,
                                         codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                         output_params=['-crf', '18', '-movflags', '+faststart'])
    writer.send(None)
    renderer = mujoco.Renderer(sim.model, width=args.width, height=args.height)
    dt_frame = 1./args.fps
    frames = int(round(args.seconds*args.fps))
    try:
        for frame in range(frames):
            sim.step(dt_frame, walk=[speed, 0., 0.])
            pos = sim.data.qpos[:3]
            if args.camera == 'fixed':
                cam = camera_for([0., -.42, .12], azimuth=58, elevation=-20, distance=1.55)
            else:
                cam = camera_for(pos, azimuth=42, elevation=-24, distance=1.15)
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
    score, info = evaluate(params, args.seconds)
    print(json.dumps({'score': round(score, 4), 'parameters': params.tolist(), 'evaluation': info,
                      'policy': str(Path(args.policy))}, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser('train')
    p.add_argument('--seconds', type=float, default=8.)
    p.add_argument('--generations', type=int, default=4)
    p.add_argument('--population', type=int, default=12)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--output', default=str(ROOT/'runs'/'flat-creep-r1.json'))
    p.set_defaults(func=train)
    p = sub.add_parser('record')
    p.add_argument('--policy', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seconds', type=float, default=8.)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=352)
    p.add_argument('--camera', choices=('fixed', 'tracking'), default='fixed')
    p.set_defaults(func=record)
    p = sub.add_parser('evaluate')
    p.add_argument('--policy', required=True)
    p.add_argument('--seconds', type=float, default=8.)
    p.set_defaults(func=evaluate_command)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
