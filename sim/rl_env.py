"""Gymnasium environment: creep/IK prior + small RL residual (spider-repo hybrid style).

The crawl controller in quad_direct.py computes joint targets from a velocity
command; the policy only learns a 12-dim joint-position residual added on top
(scaled to +-0.1 rad by default), so walking structure comes from the prior and
RL only learns disturbance rejection / efficiency corrections.

Observations are proprioceptive only (student-style, no terrain sensing):
  projected gravity (3), base angular velocity (3), velocity command (3),
  joint positions rel. nominal (12), joint velocities (12), last action (12),
  gait phase sin/cos (2) = 47 dims.
"""
from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from quad_direct import QuadSim, load_robot


def quat_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


class QuadWalkEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, terrain=(), target_speed=.09, residual_scale=.1,
                 episode_s=12., control_dt=.05, seed=None, stair_probe=.12,
                 start=(0., 0., 0.)):
        super().__init__()
        self.terrain = terrain
        self.start = start
        self.target_speed = target_speed
        self.residual_scale = residual_scale
        self.episode_s = episode_s
        self.control_dt = control_dt
        self.stair_probe = stair_probe
        self.n_actions = 12
        self.action_space = spaces.Box(-1., 1., (self.n_actions,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (47,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.sim = None
        self.last_action = np.zeros(self.n_actions)
        self.nominal = None

    def _make_sim(self):
        robot = copy.deepcopy(load_robot())
        if self.stair_probe and self.terrain:
            robot['gait']['probeAheadM'] = self.stair_probe
        sim = QuadSim(robot=robot, terrain=self.terrain, start=self.start)
        sim.residual = np.zeros(12)
        for _ in range(5):
            sim.step(.1)
        return sim

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim = self._make_sim()
        self.nominal = self.sim.data.qpos[self.sim.qidx].copy()
        self.last_action = np.zeros(self.n_actions)
        self.sim.residual[:] = 0
        return self._obs(), {}

    def _obs(self):
        sim = self.sim
        q = sim.data.qpos[3:7]
        rot = quat_rotmat(q)
        grav = rot.T @ np.array([0., 0., -1.])
        angvel = sim.data.qvel[3:6] * .25
        phase = (sim.walk_time / sim.gait['periodS']) % 1 if sim.gait else 0.
        cmd = np.array([self.target_speed, 0., 0.])
        jpos = (sim.data.qpos[sim.qidx] - self.nominal)
        jvel = sim.data.qvel[sim.vidx] * .05
        obs = np.concatenate([
            grav, angvel, cmd, jpos, np.clip(jvel, -4., 4.),
            self.last_action, [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)],
        ]).astype(np.float32)
        return obs

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1., 1.)
        sim = self.sim
        sim.residual = action * self.residual_scale
        state = sim.step(self.control_dt, walk=[self.target_speed, 0., 0.])
        self.last_action = action.copy()

        q = sim.data.qpos[3:7]
        rot = quat_rotmat(q)
        grav = rot.T @ np.array([0., 0., -1.])
        # body velocity in world, forward = -Y at yaw 0
        vel = sim.data.qvel[:3]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        fwd = np.array([-np.sin(yaw), -np.cos(yaw)])
        v_forward = float(vel[:2] @ fwd)
        v_lat = float(vel[:2] @ np.array([fwd[1], -fwd[0]]))
        yaw_rate = float(sim.data.qvel[5])

        contacts = np.asarray(state['contactForces'], dtype=float)
        support = int(np.sum(contacts > 1.))
        reward = (
            2.0 * float(np.clip(v_forward / self.target_speed, -.5, 1.2))  # 线性速度跟踪：不动为零，旧 exp 核在小目标速度下站着也拿满分（已验证被刷分）
            - .5 * v_lat ** 2 * 10.                                     # lateral velocity
            - .3 * yaw_rate ** 2                                        # yaw stability
            - .5 * float(grav[0] ** 2 + grav[1] ** 2)                   # body orientation (kept mild: stair climbing NEEDS nose-up pitch, strong penalty fights it)
            - 2e-3 * float(np.sum(np.square(sim.data.actuator_force)))  # torque cost
            - .02 * float(np.sum(np.square(action - getattr(self, '_prev_act', action))))  # action rate
            + .02                                                       # alive bonus
        )
        if support == 0:
            reward -= .5                                                # flight is not walking
        self._prev_act = action.copy()
        terminated = bool(sim.fallen)
        if terminated:
            reward -= 5.
        truncated = sim.time >= self.episode_s
        return self._obs(), float(reward), terminated, truncated, {
            'v_forward': v_forward, 'support': support,
            'position': state['position'],
        }


def make_env(rank, seed=0, **kwargs):
    def _init():
        env = QuadWalkEnv(**kwargs)
        env.reset(seed=seed + rank)
        return env
    return _init
