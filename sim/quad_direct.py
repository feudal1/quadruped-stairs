"""Direct joint-target MuJoCo bridge for the real quadruped (FeudalWorld stair gym).

stdin/stdout JSONL protocol, one request per line:
  {"op":"reset","session":"s","terrain":[{min,max}...],"start":[x,y,z]} -> state
  {"op":"step","session":"s","seconds":0.1,"targets":[12 rad],
   "walk":[vFwd,vLat,yawRate]}                                       -> state
  {"op":"close","session":"s"}                                          -> closed

Two control modes per step:
- "walk" non-zero -> crawl gait (ported from locomotion.py): body-frame
  velocity command; legs step one at a time in `gait.order`, swing feet use
  a C2 endpoint profile, footholds follow a smoothed world reference frame.
- otherwise -> raw per-joint radian targets (leg order = robot-quad.json
  legs x jointOrder), rate-limited, command-delayed and clipped to limits.
Both drive the same torque-limited PD law as the hexapod bridge.
"""
from __future__ import annotations
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np

from locomotion import xml_model, model_hash, ik, fk, rz

ROOT = Path(__file__).resolve().parent
CONTROLLER_REVISION = 'quad-direct-v1'


def load_robot():
    return json.loads((ROOT / 'robot-quad.json').read_text(encoding='utf-8'))


class QuadSim:
    def __init__(self, robot=None, terrain=(), start=(0, 0, 0)):
        self.robot = robot or load_robot()
        self.model = mj.MjModel.from_xml_string(xml_model(self.robot, terrain))
        self.data = mj.MjData(self.model)
        self.dt = self.model.opt.timestep
        a = self.robot['actuators']
        n = self.leg_count = len(self.robot['legs'])
        self.joints = [self.model.joint(f"{leg['id']}_{name}").id
                       for leg in self.robot['legs'] for name in a['jointOrder']]
        self.qidx = self.model.jnt_qposadr[self.joints]
        self.vidx = self.model.jnt_dofadr[self.joints]
        self.foot_ids = np.array([self.model.geom(f'foot{i}').id for i in range(n)])
        self.torso = self.model.body('torso').id
        self.data.qpos[:3] = [start[0], start[1], start[2] + self.robot['body']['heightM']]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        mj.mj_forward(self.model, self.data)
        self.limits = np.tile(np.array(a['limitsRad']), (n, 1))
        # Start in the CAD rest pose (all-zero joints are the assembled stance).
        self.targets = np.zeros(3 * n)
        self.desired = np.zeros(3 * n)
        self.filtered = np.zeros(3 * n)
        self.queue = deque()
        self.delay = a['delayS']
        self.time = 0.
        self.control_time = 0.
        self.fallen = False
        self.contact_forces = np.zeros(n)
        # ---- 爬行步态（从 locomotion.py Simulation 移植，n 条腿通用） ----
        g = {'heightM': self.robot['body']['heightM'], 'spread': 1., 'periodS': 1.1,
             'duty': .75, 'liftM': .045, 'speedMps': .12, 'yawRps': .6,
             'order': [2, 0, 3, 1][:n] if n <= 4 else list(range(n))}
        self.gait = {**g, **self.robot.get('gait', {})}
        self.home = np.array([fk(self.robot, i, [0, 0, 0]) for i in range(n)])
        self.home[:, :2] *= self.gait['spread']
        self.home[:, 2] = -self.gait['heightM'] + self.robot['links']['footRadiusM']
        # Match the initial joint pose to the requested crawl height instead of
        # dropping the torso onto a zero-joint pose that is only correct for the
        # CAD nominal height.
        initial = []
        self.data.qpos[2] = start[2] + self.gait['heightM']
        for i in range(n):
            q, _ = ik(self.robot, i, self.home[i])
            self.data.qpos[self.qidx[3*i:3*i+3]] = q
            initial.extend(q)
        mj.mj_forward(self.model, self.data)
        self.targets = np.array(initial)
        self.desired = self.targets.copy()
        self.filtered = self.targets.copy()
        self.feet = self.data.geom_xpos[self.foot_ids].copy()
        self.starts = self.feet.copy()
        self.ftargets = self.feet.copy()
        self.swing = np.zeros(n, dtype=bool)
        self.command = np.zeros(3)
        self.velocity = np.zeros(3)
        self.reference = self.data.qpos[:3].copy()
        self.reference_yaw = 0.
        self.walk_time = 0.
        # 地形盒（悬空踏板薄板也在内）：摆腿落点高度直接探测盒顶
        self.terrain_boxes = [(np.asarray(b['min'], float), np.asarray(b['max'], float))
                              for b in terrain]

    def ground_z(self, x, y):
        top = 0.
        for lo, hi in self.terrain_boxes:
            if lo[0] - 1e-6 <= x <= hi[0] + 1e-6 and lo[1] - 1e-6 <= y <= hi[1] + 1e-6:
                top = max(top, hi[2])
        return top

    def body_yaw(self):
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def gait_active(self):
        return (np.linalg.norm(self.command[:2]) > 1e-6 or abs(self.command[2]) > 1e-6
                or np.linalg.norm(self.velocity) > 1e-4 or self.swing.any())

    def contacts(self):
        forces = np.zeros(self.leg_count)
        for k in range(self.data.ncon):
            contact = self.data.contact[k]
            pair = (int(contact.geom1), int(contact.geom2))
            for i, foot in enumerate(self.foot_ids):
                if foot in pair:
                    other = pair[1] if pair[0] == foot else pair[0]
                    if self.model.geom_bodyid[other] != 0:
                        continue
                    f = np.zeros(6)
                    mj.mj_contactForce(self.model, self.data, k, f)
                    if abs(contact.frame[2]) > .7:
                        forces[i] += max(0., f[0])
        return forces

    def control(self):
        a = self.robot['actuators']
        period = 1 / a['controlHz']
        n = self.leg_count
        rate = np.tile(a['maxSpeedRadS'], n) * period
        if self.gait_active():
            # ---- 爬行步态：速度平滑 → 参考系推进 → 逐腿摆动/支撑 → IK 出关节目标 ----
            self.velocity += np.clip(self.command - self.velocity,
                                     [-.08 * period] * 2 + [-.5 * period],
                                     [.08 * period] * 2 + [.5 * period])
            if self.fallen:
                self.velocity[:] = 0
            moving = np.linalg.norm(self.velocity[:2]) > 1e-4 or abs(self.velocity[2]) > 1e-4
            if moving or self.swing.any():
                self.walk_time += period
            self.reference[:2] += self.velocity[:2] * period
            error = self.reference[:2] - self.data.qpos[:2]
            norm = np.linalg.norm(error)
            if norm > .025:
                self.reference[:2] = self.data.qpos[:2] + error * .025 / norm
            self.reference_yaw += self.velocity[2] * period
            stance = [i for i in range(n) if not self.swing[i]]
            if stance:
                self.reference[2] = (float(np.median(self.feet[stance, 2]))
                                     - self.robot['links']['footRadiusM'] + self.gait['heightM'])
            rotation = rz(self.reference_yaw)
            for i in range(n):
                slot = self.gait['order'].index(i)
                phase = (self.walk_time / self.gait['periodS'] - slot / n) % 1
                swing_now = phase >= self.gait['duty'] and (moving or self.swing[i])
                if swing_now and not self.swing[i]:
                    self.starts[i] = self.feet[i]
                    self.ftargets[i] = self.reference + rotation @ self.home[i]
                    self.ftargets[i, :2] += self.velocity[:2] * (self.gait['periodS'] * self.gait['duty'] * .5)
                    self.ftargets[i, 2] = self.ground_z(*self.ftargets[i, :2]) + self.robot['links']['footRadiusM']
                if swing_now:
                    u = float(np.clip((phase - self.gait['duty']) / (1 - self.gait['duty']), 0, 1))
                    blend = u ** 3 * (10 + u * (-15 + 6 * u))
                    self.feet[i] = self.starts[i] + blend * (self.ftargets[i] - self.starts[i])
                    self.feet[i, 2] += self.gait['liftM'] * 64 * u ** 3 * (1 - u) ** 3
                elif self.swing[i]:
                    self.feet[i] = self.ftargets[i].copy()
                self.swing[i] = swing_now
            desired = []
            for i in range(n):
                q, _ = ik(self.robot, i, rotation.T @ (self.feet[i] - self.reference))
                desired.extend(q)
            self.targets = np.array(desired)
        self.filtered += np.clip(self.targets - self.filtered, -rate, rate)
        self.queue.append((self.time + self.delay, self.filtered.copy()))
        while self.queue and self.queue[0][0] <= self.time + 1e-9:
            _, self.desired = self.queue.popleft()

    def step(self, seconds, targets=None, walk=None):
        if walk is not None:
            w = np.asarray(walk, dtype=float)
            if w.shape != (3,) or not np.isfinite(w).all():
                raise ValueError('finite walk[3] required')
            # 体坐标指令 → 世界系速度：前进 = 机体 -y 方向
            vxy = rz(self.body_yaw())[:2, :2] @ np.array([w[1], -w[0]])
            speed = np.linalg.norm(vxy)
            if speed > self.gait['speedMps']:
                vxy *= self.gait['speedMps'] / speed
            self.command = np.array([vxy[0], vxy[1],
                                     float(np.clip(w[2], -self.gait['yawRps'], self.gait['yawRps']))])
        if targets is not None:
            t = np.asarray(targets, dtype=float)
            if t.shape != (3 * self.leg_count,) or not np.isfinite(t).all():
                raise ValueError(f'finite targets[{3 * self.leg_count}] required')
            self.targets = np.clip(t, self.limits[:, 0], self.limits[:, 1])
        steps = max(1, round(min(.25, max(.002, float(seconds))) / self.dt))
        a = self.robot['actuators']
        kp = np.tile(a['kp'], self.leg_count)
        kd = np.tile(a['kd'], self.leg_count)
        effort = np.tile(a['effortNm'], self.leg_count)
        speed_limit = np.tile(a['maxSpeedRadS'], self.leg_count)
        for _ in range(steps):
            if self.time >= self.control_time - 1e-8:
                self.control()
                self.control_time += 1 / a['controlHz']
            velocity = self.data.qvel[self.vidx]
            torque = kp * (self.desired - self.data.qpos[self.qidx]) - kd * velocity
            driving = torque * velocity > 0
            limits = effort * np.where(driving, np.maximum(0., 1 - np.abs(velocity) / speed_limit), 1.)
            self.data.ctrl[:] = np.clip(torque, -limits, limits)
            if self.fallen:
                self.data.ctrl[:] = np.clip(-kd * velocity, -effort * .3, effort * .3)
            mj.mj_step(self.model, self.data)
            self.time += self.dt
            matrix = self.data.xmat[self.torso].reshape(3, 3)
            if not np.isfinite(self.data.qpos).all() or matrix[2, 2] < math.cos(.7) or self.data.qpos[2] < .08:
                self.fallen = True
        self.contact_forces = self.contacts()
        return self.state()

    def state(self):
        return {'time': self.time, 'position': self.data.qpos[:3].tolist(),
                'quaternion': self.data.qpos[3:7].tolist(),
                'joints': self.data.qpos[self.qidx].tolist(),
                'targets': self.desired.tolist(),
                'feet': self.data.geom_xpos[self.foot_ids].tolist(),
                'contactForces': self.contact_forces.tolist(),
                'fallen': self.fallen,
                'modelHash': model_hash(self.robot), 'calibrated': False,
                'controllerRevision': CONTROLLER_REVISION}


def serve():
    robot = load_robot()
    sessions = {}
    for line in sys.stdin:
        try:
            request = json.loads(line)
            sid = str(request.get('session', 'default'))[:80]
            sessions = {key: value for key, value in sessions.items() if time.monotonic() - value[1] < 60}
            if request.get('op') == 'close':
                sessions.pop(sid, None)
                result = {'closed': True}
            elif request.get('op') == 'reset':
                if len(sessions) >= 8 and sid not in sessions:
                    raise ValueError('too many simulation sessions')
                sessions[sid] = (QuadSim(robot, terrain=request.get('terrain', []),
                                         start=request.get('start', [0, 0, 0])), time.monotonic())
                result = sessions[sid][0].state()
            else:
                if sid not in sessions:
                    raise ValueError('simulation session missing; reset required')
                sim, _ = sessions[sid]
                result = sim.step(request.get('seconds', .1), request.get('targets'), request.get('walk'))
                sessions[sid] = (sim, time.monotonic())
            print(json.dumps({'id': request.get('id'), 'state': result}), flush=True)
        except Exception as exc:
            print(json.dumps({'id': locals().get('request', {}).get('id'), 'error': str(exc)}), flush=True)


if __name__ == '__main__':
    serve()
