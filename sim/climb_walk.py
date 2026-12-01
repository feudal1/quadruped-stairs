"""Event-driven stair-climb sequencer for the real quadruped (cheating-probe version).

Unlike the uniform phase crawl in quad_direct.py, stepping here is triggered by
events and body advance never overlaps a swing:

  ADVANCE  all four feet planted, dead-reckoned reference frame pushes forward
           (this is what generates propulsion, same trick as the crawl controller)
  STEP     exactly one leg swings along the three-phase lift-carry-drop profile;
           the reference frame freezes so the body does not push mid-swing

Step triggers:
  climb    a foot on lower ground has a riser within probe reach ahead of it
           (front-most feet first, so fronts climb before rears)
  stretch  a foot has fallen too far behind its home position in the reference
           frame and needs re-stepping to recover leg workspace

Terrain awareness is cheating (ground_z probes the box tops) — this validates
kinematic/sequencing feasibility only, same caveat as stair_walk.py.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np

from quad_direct import QuadSim, load_robot
from locomotion import ik, rz
from stair_walk import stairs_terrain, walk_step
from flat_walk import gait_dict, camera_for, save_json, load_policy

ROOT = Path(__file__).resolve().parent


class Climber:
    def __init__(self, sim, speed=.05, swing_dur=.65, lift=None, probe=.12,
                 lead=.025, land=.02, stretch=.085):
        self.sim = sim
        self.robot = sim.robot
        self.n = sim.leg_count
        self.foot_r = self.robot['links']['footRadiusM']
        self.height = float(sim.gait['heightM'])
        self.speed = speed
        self.swing_dur = swing_dur
        self.lift = float(lift if lift is not None else sim.gait['liftM'])
        self.probe = probe
        self.lead = lead
        self.land = land
        self.stretch = stretch
        self.feet = sim.data.geom_xpos[sim.foot_ids].copy()
        self.home = sim.home.copy()
        self.ref = sim.data.qpos[:3].copy()
        self.ref_yaw = 0.
        self.swing_leg = -1
        self.swing_t = 0.
        self.swing_start = np.zeros(3)
        self.swing_target = np.zeros(3)
        self.forward = np.array([0., -1.])  # stairs ascend toward world -Y
        self.step_count = 0

    def ground(self, x, y):
        return self.sim.ground_z(x, y)

    def scan_step_up(self, x, y, max_d):
        """Highest ground reachable scanning forward from (x,y) up to max_d.
        Returns (height_gain, distance_to_riser) or None."""
        base = self.ground(x, y)
        best = None
        for k in range(1, int(max_d / .01) + 1):
            d = k * .01
            z = self.ground(x + self.forward[0] * d, y + self.forward[1] * d)
            if z > base + .015 and (best is None or z >= best[0] + base):
                best = (z - base, d)
        return best

    def nominal_foothold(self, i):
        rot = rz(self.ref_yaw)
        t = self.ref + rot @ self.home[i]
        t[:2] += self.forward * .02
        t[2] = self.ground(t[0], t[1]) + self.foot_r
        hit = self.scan_step_up(t[0], t[1], self.probe)
        if hit is not None:
            gain, d = hit
            ld = d + self.land
            t[0] += self.forward[0] * ld
            t[1] += self.forward[1] * ld
            t[2] = self.ground(t[0], t[1]) + self.foot_r
        return t

    def leg_forwardness(self, i):
        return float((self.feet[i, :2] - self.ref[:2]) @ self.forward)

    def pick_step_leg(self):
        rot = rz(self.ref_yaw)
        best = None
        for i in range(self.n):
            # climb trigger: current foot on low ground, riser ahead within probe。
            # 但足端领先机体超过 maxlead 时禁止继续上爬——前腿抢跑太远腿跨拉爆，
            # 机体再也跟不上（实测前腿连跨两级后死锁）。
            lead = self.leg_forwardness(i)
            hit = self.scan_step_up(self.feet[i, 0], self.feet[i, 1], self.probe) if lead < .28 else None
            # stretch trigger: foot behind home in reference frame
            rel = rot.T @ (self.feet[i] - self.ref)
            behind = float((self.home[i, :2] - rel[:2]) @ self.forward)
            score = 0.
            if hit is not None and hit[0] > .015:
                score += 2. + hit[0] * 10.
            if behind > self.stretch:
                score += 1. + behind * 5.
            if score <= 0.:
                continue
            score += lead * 1.5
            if best is None or score > best[0]:
                best = (score, i)
        return best[1] if best else -1

    def begin_swing(self, i):
        self.swing_leg = i
        self.swing_t = 0.
        self.swing_start = self.feet[i].copy()
        # 爬升落点直接从当前足位向前扫描：竖板在probe范围内就跨上踏板，
        # 否则退回名义落足点（参考系+home）。旧版从名义点扫描，名义点够不到
        # 竖板时永远落在原地——触发扫描和落点扫描不一致导致的空踏死循环。
        hit = self.scan_step_up(self.feet[i, 0], self.feet[i, 1], self.probe)
        if hit is not None:
            _, d = hit
            ld = d + self.land
            t = self.feet[i].copy()
            t[:2] += self.forward * ld
            t[2] = self.ground(t[0], t[1]) + self.foot_r
            self.swing_target = t
        else:
            self.swing_target = self.nominal_foothold(i)
        # 落点领先上限：踏得太靠前腿跨拉爆后机体永远跟不上（死锁根因），
        # 宁可不爬这一步也不能把脚送到机体跟不上位置。
        tlead = float((self.swing_target[:2] - self.ref[:2]) @ self.forward)
        if tlead > .2:
            excess = tlead - .2
            self.swing_target[:2] -= self.forward * excess
            self.swing_target[2] = self.ground(*self.swing_target[:2]) + self.foot_r
        # never step backward: clamp target not behind current foot along forward
        adv = float((self.swing_target[:2] - self.swing_start[:2]) @ self.forward)
        if adv < .01:
            self.swing_target[:2] = self.swing_start[:2] + self.forward * .01
            self.swing_target[2] = self.ground(*self.swing_target[:2]) + self.foot_r
        self.step_count += 1

    def update(self, dt):
        if self.swing_leg >= 0:
            self.swing_t += dt
            u = min(self.swing_t / self.swing_dur, 1.)
            start, target = self.swing_start, self.swing_target
            uh = min(u / .9, 1.)
            blend = uh ** 3 * (10 + uh * (-15 + 6 * uh))
            self.feet[self.swing_leg, :2] = start[:2] + blend * (target[:2] - start[:2])
            apex = max(start[2], target[2]) + self.lift
            if u < .3:
                w = u / .3
                w = w * w * (3 - 2 * w)
                self.feet[self.swing_leg, 2] = start[2] + w * (apex - start[2])
            elif u < .55:
                self.feet[self.swing_leg, 2] = apex
            elif u < .9:
                w = (u - .55) / .35
                w = w * w * (3 - 2 * w)
                self.feet[self.swing_leg, 2] = apex + w * (target[2] - apex)
            else:
                self.feet[self.swing_leg, 2] = target[2]
            if u >= 1.:
                self.feet[self.swing_leg] = self.swing_target
                self.swing_leg = -1
        else:
            # ADVANCE: reference pushes forward, feet stay anchored; z follows support.
            # 横向纠偏：x 漂移转成行进方向横向分量，把机器人导回楼梯中线
            # （时序机没有爬楼控制器的航向保持，纯前向固定会越走越偏）。
            bx = float(self.sim.data.qpos[0])
            direction = np.array([-bx * .6, -1.])
            self.forward = direction / np.linalg.norm(direction)
            self.ref[:2] += self.forward * self.speed * dt
            error = self.ref[:2] - self.sim.data.qpos[:2]
            norm = float(np.linalg.norm(error))
            if norm > self.lead:
                self.ref[:2] = self.sim.data.qpos[:2] + error * self.lead / norm
            self.ref[2] = (float(np.median(self.feet[:, 2])) - self.foot_r + self.height)
            leg = self.pick_step_leg()
            if leg >= 0:
                self.begin_swing(leg)

    def joint_targets(self):
        rot = rz(self.ref_yaw)
        out = []
        for i in range(self.n):
            q, _ = ik(self.robot, i, rot.T @ (self.feet[i] - self.ref))
            out.extend(q)
        return np.array(out)

    def step(self, dt):
        self.update(dt)
        return self.sim.step(dt, targets=self.joint_targets())


def make_climb_sim(params, terrain, probe=.12):
    robot = copy.deepcopy(load_robot())
    robot['gait'].update(gait_dict(params))
    robot['gait']['probeAheadM'] = probe
    return QuadSim(robot=robot, terrain=terrain)


def evaluate_climb(params, seconds=30., rise=.08, tread=.20, count=5,
                   speed=.05, swing_dur=.65, verbose=False):
    terrain = stairs_terrain(rise=rise, tread=tread, count=count)
    sim = make_climb_sim(params, terrain)
    for _ in range(5):
        sim.step(.1)
    climber = Climber(sim, speed=speed, swing_dur=swing_dur)
    start = sim.data.qpos[:3].copy()
    t_end = sim.time + seconds
    while sim.time < t_end and not sim.fallen:
        climber.step(.02)
    end = sim.data.qpos[:3].copy()
    climb = float(end[2] - start[2])
    progress = float(start[1] - end[1])
    info = {
        'climbM': round(climb, 3),
        'progressM': round(progress, 3),
        'endY': round(float(end[1]), 3),
        'fallen': bool(sim.fallen),
        'steps': climber.step_count,
        'topHeightM': count * rise,
        'success': bool(not sim.fallen and climb > count * rise - .5 * rise),
    }
    return climb, info, climber


def train(args):
    # coordinate descent-ish random search over sequencer knobs + gait params
    rng = np.random.default_rng(args.seed)
    best = {
        'params': list(np.array([1.2, .75, .07, .1, 1.0, .20])),
        'speed': .05, 'swing_dur': .65,
    }
    def score_of(cfg):
        climb, info, _ = evaluate_climb(cfg['params'], seconds=args.seconds,
                                        speed=cfg['speed'], swing_dur=cfg['swing_dur'])
        return climb + .2 * info['progressM'] - (2. if info['fallen'] else 0.), info
    best_score, best_info = score_of(best)
    print('baseline', round(best_score, 3), best_info)
    for it in range(1, args.iterations + 1):
        cfg = copy.deepcopy(best)
        key = rng.choice(['params', 'speed', 'swing_dur'])
        if key == 'params':
            idx = int(rng.integers(0, 6))
            scale = [.12, .03, .01, .015, .05, .008][idx]
            cfg['params'][idx] = float(np.clip(cfg['params'][idx] + rng.normal(0, scale),
                                               [.8, .66, .025, .06, .85, .17][idx],
                                               [1.6, .86, .07, .16, 1.15, .215][idx]))
        elif key == 'speed':
            cfg['speed'] = float(np.clip(cfg['speed'] + rng.normal(0, .012), .02, .09))
        else:
            cfg['swing_dur'] = float(np.clip(cfg['swing_dur'] + rng.normal(0, .1), .4, 1.0))
        score, info = score_of(cfg)
        if score > best_score:
            best, best_score, best_info = cfg, score, info
            print(f'iter {it}: improved score={score:.3f} {info} cfg={ {k: v for k, v in cfg.items() if k != "params"} }')
        elif it % 10 == 0:
            print(f'iter {it}: score={score:.3f} best={best_score:.3f}')
    result = {'score': round(float(best_score), 4), 'config': best, 'evaluation': best_info,
              'controller': 'climb-sequencer-v1', 'status': 'complete',
              'caveat': 'Event-driven sequencing with cheating terrain probe. Kinematic feasibility test only.'}
    save_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def record(args):
    payload = json.loads(Path(args.policy).read_text(encoding='utf-8'))
    cfg = payload.get('config', {})
    params = cfg.get('params', [1.2, .75, .07, .1, 1.0, .20])
    terrain = stairs_terrain(rise=args.rise, tread=args.tread, count=args.steps)
    sim = make_climb_sim(params, terrain)
    for _ in range(5):
        sim.step(.1)
    climber = Climber(sim, speed=cfg.get('speed', .05), swing_dur=cfg.get('swing_dur', .65))
    writer = imageio_ffmpeg.write_frames(args.output, (args.width, args.height), fps=args.fps,
                                         codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                         output_params=['-crf', '18', '-movflags', '+faststart'])
    writer.send(None)
    renderer = mujoco.Renderer(sim.model, width=args.width, height=args.height)
    dt_frame = 1. / args.fps
    acc = 0.
    frames = int(round(args.seconds * args.fps))
    try:
        for frame in range(frames):
            acc += dt_frame
            while acc >= .02:
                climber.step(.02)
                acc -= .02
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
    print(json.dumps({'video': str(Path(args.output)), 'position': sim.data.qpos[:3].tolist(),
                      'fallen': bool(sim.fallen), 'steps': climber.step_count}, indent=2))


def evaluate_command(args):
    payload = json.loads(Path(args.policy).read_text(encoding='utf-8'))
    cfg = payload.get('config', {})
    params = cfg.get('params', [1.2, .75, .07, .1, 1.0, .20])
    climb, info, _ = evaluate_climb(params, seconds=args.seconds,
                                    speed=cfg.get('speed', .05),
                                    swing_dur=cfg.get('swing_dur', .65))
    print(json.dumps({'climb': round(climb, 3), 'evaluation': info}, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser('train')
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--iterations', type=int, default=40)
    p.add_argument('--seed', type=int, default=2033)
    p.add_argument('--output', default=str(ROOT / 'runs' / 'climb-seq-r1.json'))
    p.set_defaults(func=train)
    p = sub.add_parser('record')
    p.add_argument('--policy', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=352)
    p.add_argument('--camera', choices=('fixed', 'tracking'), default='tracking')
    p.add_argument('--rise', type=float, default=.08)
    p.add_argument('--tread', type=float, default=.20)
    p.add_argument('--steps', type=int, default=5)
    p.set_defaults(func=record)
    p = sub.add_parser('evaluate')
    p.add_argument('--policy', required=True)
    p.add_argument('--seconds', type=float, default=30.)
    p.set_defaults(func=evaluate_command)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
