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


def beam_boxes(width, height):
    # Elevated narrow beam along -Y (the walk direction): missing it drops a
    # foot `height` lower onto the floor; on-beam targets probe the box top
    # through QuadSim.ground_z, so the controller needs no changes.
    return [{'min': [-width/2, -3.0, 0.], 'max': [width/2, .8, height]}]


def beam_ground(width):
    # Void-flanked beam: the beam is the ONLY ground. A foot missing it finds
    # no support at all (straddling beside it is physically impossible), which
    # closes the exploit where the search ignores the beam and walks the floor.
    return {'min': [-width/2, -3.0, -.3], 'max': [width/2, .8, 0.]}


def bounds_for(beam_width):
    # Beam walking needs a much narrower stance than the flat optimum
    # (spread~0.55 puts foot centres inside a 0.30 m beam); also allow a
    # lower body and slower command speed.
    if beam_width > 0:
        return (np.array([.8, .66, .025, .04, .35, .15], dtype=float),
                np.array([1.6, .86, .07, .16, 1.15, .235], dtype=float))
    return LOW, HIGH


def gait_dict(params, low=LOW, high=HIGH):
    values = np.clip(np.asarray(params, dtype=float), low, high)
    return dict(zip(PARAM_NAMES, values))


def make_sim(params, beam=None):
    robot = copy.deepcopy(load_robot())
    low, high = bounds_for(beam[0] if beam else 0.)
    robot['gait'].update(gait_dict(params, low, high))
    if not beam:
        return QuadSim(robot=robot)
    width, height, void = beam
    if void:
        return QuadSim(robot=robot, start=(0., 0., 0.), ground=beam_ground(width))
    return QuadSim(robot=robot, terrain=beam_boxes(width, height), start=(0., 0., height))


def yaw_from_quat(q):
    w, x, y, z = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def evaluate(params, seconds=8., beam=None):
    low, high = bounds_for(beam[0] if beam else 0.)
    params = np.clip(np.asarray(params, dtype=float), low, high)
    sim = make_sim(params, beam)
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
    off_beam_samples = 0
    beam_support_sum = 0.
    peak_force = 0.
    while sim.time < seconds and not sim.fallen:
        state = sim.step(.05, walk=[speed, 0., 0.])
        contacts = np.asarray(state['contactForces'], dtype=float)
        support = int(np.sum(contacts > 1.))
        support_sum += support/4.
        min_support = min(min_support, support)
        flight_samples += int(support == 0)
        if beam:
            feet = np.asarray(state['feet'], dtype=float)
            top = 0. if beam[2] else beam[1]
            on_beam = (contacts > 1.) & (np.abs(feet[:, 0]) <= beam[0]/2 + .005) \
                      & (feet[:, 2] >= top - .02)
            off_beam_samples += int(np.any((contacts > 1.) & ~on_beam))
            beam_support_sum += float(np.sum(on_beam))/max(1, support)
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
    # Fraction of sampled control steps where a loaded foot rested off the
    # beam (floor straddle) and the mean share of support actually on beam.
    off_beam_fraction = off_beam_samples/max(1, samples) if beam else 0.
    beam_support = beam_support_sum/max(1, samples) if beam else 1.
    expected = speed*float(seconds)
    # Progress is useful only if it remains a supported creep. Lateral drift,
    # yaw drift, support loss, flight and saturation-like peak torque are all
    # penalized so ballistic hopping cannot win the search. On a beam, loaded
    # feet planted off it are heavily priced so straddling cannot win either.
    score = (progress
             - 1.8*lateral
             - .7*abs(yaw)
             - 1.5*flight_fraction
             - 2.0*max(0., .68-support_fraction)
             - (.8 if min_support == 0 else .3 if min_support == 1 else 0.)
             - 2.0*off_beam_fraction
             - (2. if sim.fallen else 0.))
    success = (not sim.fallen and progress > .38*expected and lateral < .12
               and abs(yaw) < .25 and flight_fraction <= .01 and min_support >= 2
               and off_beam_fraction <= .02)
    return float(score), {
        'progressM': round(progress, 3),
        'expectedM': round(expected, 3),
        'actualSpeedMps': round(progress/duration, 3),
        'lateralM': round(lateral, 3),
        'yawRad': round(yaw, 3),
        'supportFraction': round(support_fraction, 3),
        'minSupport': int(min_support),
        'flightFraction': round(flight_fraction, 3),
        'offBeamFraction': round(off_beam_fraction, 3),
        'beamSupportFraction': round(beam_support, 3),
        'peakActuatorForce': round(peak_force, 2),
        'durationS': round(duration, 2),
        'fallen': bool(sim.fallen),
        'success': bool(success),
    }


def _evaluate_worker(args):
    params, seconds, beam = args
    score, info = evaluate(params, seconds, beam)
    return score, list(np.asarray(params, dtype=float)), info


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


def train(args):
    beam = (args.beam_width, args.beam_height, args.beam_void) if args.beam_width > 0 else None
    low, high = bounds_for(args.beam_width)
    rng = np.random.default_rng(args.seed)
    mean = np.asarray(BASELINE, dtype=float)
    if args.init:
        mean = np.asarray(load_policy(args.init)[1], dtype=float)
    mean = np.clip(mean, low, high)
    scale = np.array([.14, .035, .009, .018, .05, .008])
    if beam:
        # On a beam the search must start inside the feasible narrow-stance
        # band (~spread .4-.5 for a .30 m beam): a wide-spread seed tips off
        # the beam during settle, so every candidate dies in 0.5 s and CEM
        # gets no gradient at all.
        mean[4] = min(mean[4], .45)
        scale[4] = .1
    history = []
    best_score, best_info = evaluate(mean, args.seconds, beam)
    best_params = mean.copy()
    history.append({'generation': 0, 'parameters': mean.tolist(), 'score': best_score, **best_info})
    print(f'baseline: score={best_score:.3f} {best_info}')
    for generation in range(1, args.generations+1):
        candidates = np.clip(mean + rng.normal(0, scale, (args.population, len(mean))), low, high)
        candidates[0] = best_params  # incumbent always competes: no drift off a cliff edge
        jobs = [(candidate, args.seconds, beam) for candidate in candidates]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_evaluate_worker, jobs))
        else:
            rows = [_evaluate_worker(job) for job in jobs]
        rows.sort(reverse=True, key=lambda row: row[0])
        # Candidates that die during settle (void beam, infeasible stance)
        # all score identically and carry no gradient; averaging their params
        # into the elite mean yanks the search into the dead zone. Only viable
        # rows may move the mean.
        viable = [row for row in rows
                  if not (row[2].get('fallen') and row[2].get('durationS', 0.) <= .6)]
        elite_rows = viable[:max(2, args.population//4)] or rows[:max(2, args.population//4)]
        chosen = np.array([row[1] for row in elite_rows], dtype=float)
        mean = chosen.mean(axis=0)
        scale = np.maximum(chosen.std(axis=0)*.75, scale*.35) if len(chosen) > 1 else scale*.8
        score, params, info = rows[0]
        if score > best_score:
            best_score, best_params, best_info = score, np.array(params), info
        history.append({'generation': generation, 'parameters': params, 'score': score, **info})
        print(f'generation {generation}/{args.generations}: best_score={score:.3f} progress={info["progressM"]}m support={info["supportFraction"]:.2f} flight={info["flightFraction"]:.2f}')
    final_score, final_info = evaluate(best_params, args.seconds, beam)
    result = {
        'score': round(float(final_score), 4),
        'parameters': [round(float(x), 8) for x in best_params],
        'gait': gait_dict(best_params, low, high),
        'seconds': float(args.seconds),
        'beam': ({'widthM': beam[0], 'heightM': beam[1], 'void': bool(beam[2])} if beam else None),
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
    beam = (args.beam_width, args.beam_height, args.beam_void) if args.beam_width > 0 else None
    sim = make_sim(params, beam)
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
    beam = (args.beam_width, args.beam_height, args.beam_void) if args.beam_width > 0 else None
    score, info = evaluate(params, args.seconds, beam)
    print(json.dumps({'score': round(score, 4), 'parameters': params.tolist(), 'evaluation': info,
                      'policy': str(Path(args.policy))}, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    def beam_cli(p):
        p.add_argument('--beam-width', type=float, default=0.,
                       help='narrow-beam curriculum: beam width in m (0 = flat)')
        p.add_argument('--beam-height', type=float, default=.05,
                       help='elevated mode: beam height in m; missing feet land on the floor')
        p.add_argument('--beam-void', action='store_true',
                       help='beam is the only ground; missing feet find no support')
    p = sub.add_parser('train')
    p.add_argument('--seconds', type=float, default=8.)
    p.add_argument('--generations', type=int, default=4)
    p.add_argument('--population', type=int, default=12)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--init', help='optional policy JSON to start the CEM mean from')
    p.add_argument('--output', default=str(ROOT/'runs'/'flat-creep-r1.json'))
    beam_cli(p)
    p.set_defaults(func=train)
    p = sub.add_parser('record')
    p.add_argument('--policy', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seconds', type=float, default=8.)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=352)
    p.add_argument('--camera', choices=('fixed', 'tracking'), default='fixed')
    beam_cli(p)
    p.set_defaults(func=record)
    p = sub.add_parser('evaluate')
    p.add_argument('--policy', required=True)
    p.add_argument('--seconds', type=float, default=8.)
    beam_cli(p)
    p.set_defaults(func=evaluate_command)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
