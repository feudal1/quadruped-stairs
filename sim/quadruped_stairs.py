"""MuJoCo screening model for a narrow, 8-servo sagittal-plane stair climber."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
START_X = -.55
ORDER = (0, 3, 1, 2)  # diagonal gait: front-left, rear-right, front-right, rear-left


def model_xml(tread, rise, steps, landing, body_length, track, upper, lower, mass, effort):
    terrain = ['<geom name="ground" type="plane" size="10 3 .1" pos="0 0 -.02"/>']
    for i in range(steps):
        length = tread + (landing if i == steps - 1 else 0.)
        top = (i + 1) * rise
        terrain.append(f'<geom name="step{i}" type="box" pos="{i*tread+length/2} 0 {top-.01}" size="{length/2} 1.2 .01"/>')
    legs, actuators = [], []
    hips = ((body_length / 2, -track / 2), (-body_length / 2, -track / 2),
            (body_length / 2, track / 2), (-body_length / 2, track / 2))
    for i, (x, y) in enumerate(hips):
        legs.append(f'''<body name="leg{i}_hip" pos="{x} {y} -.035">
          <joint name="hip{i}" type="hinge" axis="0 1 0" range="-1.8 1.8" damping=".6"/>
          <geom type="capsule" fromto="0 0 0 {upper} 0 0" size=".024" mass=".22"/>
          <body name="leg{i}_lower" pos="{upper} 0 0">
            <joint name="knee{i}" type="hinge" axis="0 1 0" range="-2.8 2.8" damping=".6"/>
            <geom type="capsule" fromto="0 0 0 {lower} 0 0" size=".020" mass=".18"/>
            <geom name="foot{i}" type="sphere" pos="{lower} 0 0" size=".032" mass=".08" friction="1.4 .02 .002"/>
          </body></body>''')
        actuators.extend((f'<position name="hip{i}" joint="hip{i}" kp="45" kv="3" ctrlrange="-1.8 1.8" forcerange="-{effort} {effort}"/>',
                          f'<position name="knee{i}" joint="knee{i}" kp="45" kv="3" ctrlrange="-2.8 2.8" forcerange="-{effort} {effort}"/>'))
    return f'''<mujoco><compiler angle="radian" autolimits="true"/><option timestep=".003" integrator="implicitfast"/><size njmax="2000" nconmax="500"/>
      <default><joint armature=".02"/><geom condim="3" friction="1.1 .02 .002" solref=".006 1" solimp=".95 .99 .001"/></default>
      <worldbody><light pos="0 -2 4"/>{''.join(terrain)}
      <body name="torso" pos="{START_X} 0 .34"><freejoint name="torso_free"/><geom name="chassis" type="box" size="{body_length/2} {track/2+.035} .035" mass="{mass}"/>{''.join(legs)}</body>
      </worldbody><actuator>{''.join(actuators)}</actuator></mujoco>'''


def height_at(x, tread, rise, steps, landing):
    if x < 0 or x >= steps * tread + landing:
        return 0.
    return min(steps, int(x / tread) + 1) * rise


def ik(x, z, upper, lower):
    radius = math.hypot(x, z)
    c = float(np.clip((radius * radius - upper * upper - lower * lower) / (2 * upper * lower), -1, 1))
    knee = -math.acos(c)
    hip = math.atan2(z, x) - math.atan2(lower * math.sin(knee), upper + lower * math.cos(knee))
    return float(np.clip(-hip, -1.8, 1.8)), float(np.clip(-knee, -2.8, 2.8))


class Trial:
    def __init__(self, cfg, seconds):
        self.cfg, self.seconds = cfg, seconds
        self.model = mujoco.MjModel.from_xml_string(model_xml(**cfg))
        self.data = mujoco.MjData(self.model)
        self.base = self.model.joint('torso_free').qposadr[0]
        self.feet = [self.model.geom(f'foot{i}').id for i in range(4)]
        self.act = [self.model.actuator(f'{kind}{i}').id for i in range(4) for kind in ('hip', 'knee')]
        self.hips = [self.model.joint(f'hip{i}').qposadr[0] for i in range(4)]
        self.knees = [self.model.joint(f'knee{i}').qposadr[0] for i in range(4)]
        self.hip_offsets = np.array([[cfg['body_length']/2, -cfg['track']/2],
                                     [-cfg['body_length']/2, -cfg['track']/2],
                                     [cfg['body_length']/2, cfg['track']/2],
                                     [-cfg['body_length']/2, cfg['track']/2]])

    def supports(self):
        found = {}
        for cidx, contact in enumerate(self.data.contact):
            g1, g2 = int(contact.geom1), int(contact.geom2)
            foot = next((i for i, g in enumerate(self.feet) if g in (g1, g2)), None)
            step = next((g for g in (g1, g2) if self.model.geom(g).name.startswith('step')) , None)
            if foot is not None and step is not None and abs(contact.frame[2]) > .9:
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, cidx, force)
                if force[0] > 1:
                    found[foot] = int(self.model.geom(step).name[4:]) + 1
        return found

    def rollout(self, p):
        c = self.cfg
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.base:self.base+3] = [START_X, 0., .34]
        self.data.qpos[self.base+3:self.base+7] = [1, 0, 0, 0]
        initial_angles = ik(0., .012 - (.34 - .035), c['upper'], c['lower'])
        self.data.qpos[self.hips] = initial_angles[0]
        self.data.qpos[self.knees] = initial_angles[1]
        self.data.ctrl[0::2] = initial_angles[0]
        self.data.ctrl[1::2] = initial_angles[1]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(round(.5 / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        feet = self.data.geom_xpos[self.feet].copy()
        starts, targets = feet.copy(), feet.copy()
        seq = 0
        hold = max_hold = 0.
        best_level = 0
        best_supports = 0
        max_x = float(self.data.qpos[self.base])
        frequency, stride, clearance = p
        dt = self.model.opt.timestep
        for k in range(round(self.seconds / dt)):
            t = k * dt
            slot = max(0, int(max(0., t - 1.) * frequency * 4))
            leg = ORDER[slot % 4]
            if slot != seq:
                old = ORDER[(slot - 1) % 4]
                starts[old] = self.data.geom_xpos[self.feet[old]].copy()
                targets[old] = self.data.geom_xpos[self.feet[old]].copy()
                starts[leg] = self.data.geom_xpos[self.feet[leg]].copy()
                tx = min(starts[leg, 0] + stride, starts[leg, 0] + c['tread'])
                level = height_at(tx, c['tread'], c['rise'], c['steps'], c['landing'])
                targets[leg] = [tx, starts[leg, 1], level + .032]
                seq = slot
            u = ((max(0., t - 1.) * frequency * 4) % 1.)
            desired = self.data.geom_xpos[self.feet].copy()
            if t < 1.:
                desired = feet.copy()
            else:
                smooth = u*u*(3-2*u)
                desired[leg, 0] = starts[leg, 0] + smooth*(targets[leg, 0]-starts[leg, 0])
                desired[leg, 1] = starts[leg, 1]
                desired[leg, 2] = max(starts[leg, 2], targets[leg, 2]) + clearance*math.sin(math.pi*u)
                if u > .82:
                    blend = (u-.82)/.18
                    desired[leg, 2] = max(starts[leg, 2], targets[leg, 2]) + clearance*(1-blend) + blend*targets[leg, 2]
            x, _, z = self.data.qpos[self.base:self.base+3]
            for i in range(4):
                dx = desired[i, 0] - (x + self.hip_offsets[i, 0])
                dz = desired[i, 2] - (z - .035)
                hip, knee = ik(dx, dz, c['upper'], c['lower'])
                self.data.ctrl[2*i:2*i+2] = (hip, knee)
            mujoco.mj_step(self.model, self.data)
            if k % 10 == 0:
                contacts = self.supports()
                best_supports = max(best_supports, len(contacts))
                for level in range(1, c['steps'] + 1):
                    if sum(v >= level for v in contacts.values()) >= 2:
                        best_level = max(best_level, level)
                max_x = max(max_x, float(self.data.qpos[self.base]))
                xs = self.data.geom_xpos[self.feet, 0]
                zs = self.data.geom_xpos[self.feet, 2]
                if min(xs) > (c['steps']-1)*c['tread']+.03 and min(zs) > c['steps']*c['rise']+.015 and len(contacts) >= 3 and sum(v == c['steps'] for v in contacts.values()) >= 3:
                    hold += 10*dt
                    max_hold = max(max_hold, hold)
                else:
                    hold = 0.
            if self.data.qpos[self.base+2] < .1:
                break
        return {'progress_m': round(float(self.data.qpos[self.base]-START_X), 3),
                'body_height_m': round(float(self.data.qpos[self.base+2]), 3),
                'max_supported_step': best_level, 'max_loaded_feet': best_supports,
                'top_hold_s': round(max_hold, 2), 'success': max_hold >= 3.,
                'fallen': bool(self.data.qpos[self.base+2] < .1), 'sim_seconds': round(t, 1)}


def run_trial(spec):
    cfg, p, seconds = spec
    return Trial(cfg, seconds).rollout(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tread', type=float, default=.18)
    ap.add_argument('--rise', type=float, default=.25)
    ap.add_argument('--steps', type=int, default=3)
    ap.add_argument('--landing', type=float, default=.6)
    ap.add_argument('--body-length', type=float, default=.34)
    ap.add_argument('--track', type=float, default=.20)
    ap.add_argument('--upper', type=float, default=.24)
    ap.add_argument('--lower', type=float, default=.24)
    ap.add_argument('--mass', type=float, default=3.0)
    ap.add_argument('--effort', type=float, default=12.)
    ap.add_argument('--seconds', type=float, default=60.)
    ap.add_argument('--generations', type=int, default=0)
    ap.add_argument('--population', type=int, default=24)
    ap.add_argument('--seed', type=int, default=1510)
    ap.add_argument('--output', type=Path, default=ROOT/'runs/quadruped-8servo-screen.json')
    a = ap.parse_args()
    cfg = dict(tread=a.tread, rise=a.rise, steps=a.steps, landing=a.landing,
               body_length=a.body_length, track=a.track, upper=a.upper, lower=a.lower,
               mass=a.mass, effort=a.effort)
    rng = np.random.default_rng(a.seed)
    mean = np.array([.20, .22, .12])  # leg cycles/s, stride, swing lift
    scale = np.array([.08, .06, .04])
    best = None
    history = []
    for generation in range(max(1, a.generations)):
        candidates = np.clip(mean + rng.normal(size=(a.population, len(mean)))*scale,
                             [.06, .10, .04], [.45, .32, .25])
        if best:
            candidates[0] = best[0]
        specs = [(cfg, p, a.seconds) for p in candidates]
        with ProcessPoolExecutor(max_workers=min(8, a.population)) as pool:
            rows = list(pool.map(run_trial, specs))
        ranked = sorted(zip(candidates, rows), key=lambda x: (x[1]['success'], x[1]['max_supported_step'], x[1]['progress_m'], not x[1]['fallen']))
        ranked.reverse()
        elite = ranked[:max(2, a.population//5)]
        mean = np.mean([x[0] for x in elite], axis=0)
        scale = np.maximum(scale*.75, np.std([x[0] for x in elite], axis=0))
        if best is None or (ranked[0][1]['success'], ranked[0][1]['max_supported_step'], ranked[0][1]['progress_m'], not ranked[0][1]['fallen']) > (best[1]['success'], best[1]['max_supported_step'], best[1]['progress_m'], not best[1]['fallen']):
            best = ranked[0]
        history.append({'generation': generation+1, **best[1]})
        print(history[-1], flush=True)
    if best is None:
        best_p = mean
        result = Trial(cfg, a.seconds).rollout(best_p)
    else:
        best_p, result = best
    payload = {'architecture': 'quadruped, 8 rotary servos, fixed sagittal leg planes', 'actuators': 8,
               'morphology': cfg, 'parameters': best_p.tolist(), 'result': result,
               'independent_note': 'Screening model only; simulated body posture and actuator assumptions require CAD and hardware validation.',
               'history': history}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
