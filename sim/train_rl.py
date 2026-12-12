"""PPO residual training on top of the creep/IK prior (MuJoCo + stable-baselines3).

Usage:
  python train_rl.py train --timesteps 500000 --envs 10 --output runs/ppo-flat-r1
  python train_rl.py record --model runs/ppo-flat-r1/best_model.zip --output runs/ppo-flat.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
    from rl_env import make_env, QuadWalkEnv

    kwargs = {}
    if args.stairs:
        from stair_walk import stairs_terrain
        kwargs['terrain'] = stairs_terrain(rise=args.rise, tread=args.tread, count=args.steps)
        kwargs['start'] = (0., -0.15, 0.)
        kwargs['episode_s'] = 25.
    env_kwargs = dict(target_speed=args.target_speed, **kwargs)
    venv = SubprocVecEnv([make_env(i, **env_kwargs) for i in range(args.envs)])
    eval_env = SubprocVecEnv([make_env(100 + i, **env_kwargs) for i in range(2)])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = PPO(
        'MlpPolicy', venv,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=8,
        gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.002,
        verbose=1, device='cpu',
    )
    callbacks = [
        EvalCallback(eval_env, best_model_save_path=str(out), log_path=str(out),
                     eval_freq=20000, n_eval_episodes=4, deterministic=True),
        CheckpointCallback(save_freq=50000, save_path=str(out), name_prefix='ckpt'),
    ]
    model.learn(total_timesteps=args.timesteps, callback=callbacks)
    model.save(str(out / 'final_model.zip'))
    meta = {'timesteps': args.timesteps, 'envs': args.envs, 'target_speed': args.target_speed,
            'stairs': bool(args.stairs), 'residual_scale': .1,
            'controller': 'creep-ik + ppo-residual'}
    (out / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('saved to', out)


def record(args):
    import mujoco
    import imageio_ffmpeg
    from stable_baselines3 import PPO
    from rl_env import QuadWalkEnv
    from flat_walk import camera_for

    kwargs = {}
    if args.stairs:
        from stair_walk import stairs_terrain
        kwargs['terrain'] = stairs_terrain(rise=args.rise, tread=args.tread, count=args.steps)
    env = QuadWalkEnv(**kwargs)
    obs, _ = env.reset()
    model = PPO.load(args.model, device='cpu')
    writer = imageio_ffmpeg.write_frames(args.output, (args.width, args.height), fps=args.fps,
                                         codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                         output_params=['-crf', '18', '-movflags', '+faststart'])
    writer.send(None)
    renderer = mujoco.Renderer(env.sim.model, width=args.width, height=args.height)
    dt_frame = 1. / args.fps
    acc = 0.
    frames = int(round(args.seconds * args.fps))
    term = trunc = False
    try:
        for frame in range(frames):
            acc += dt_frame
            while acc >= env.control_dt:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                acc -= env.control_dt
                if term or trunc:
                    break
            pos = env.sim.data.qpos[:3]
            if args.camera == 'fixed':
                cam = camera_for([0., -.6, .15], azimuth=58, elevation=-20, distance=1.8)
            else:
                cam = camera_for(pos, azimuth=42, elevation=-24, distance=1.2)
            renderer.update_scene(env.sim.data, camera=cam)
            writer.send(np.ascontiguousarray(renderer.render()).tobytes())
            if term or trunc:
                break
    finally:
        writer.close()
        renderer.close()
    print(json.dumps({'video': args.output, 'position': env.sim.data.qpos[:3].tolist(),
                      'fallen': bool(env.sim.fallen)}, indent=2))


def evaluate(args):
    from stable_baselines3 import PPO
    from rl_env import QuadWalkEnv
    kwargs = {}
    if args.stairs:
        from stair_walk import stairs_terrain
        kwargs['terrain'] = stairs_terrain(rise=args.rise, tread=args.tread, count=args.steps)
    env = QuadWalkEnv(**kwargs)
    model = PPO.load(args.model, device='cpu')
    rows = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        start = env.sim.data.qpos[:3].copy()
        tot, steps = 0., 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            tot += r
            steps += 1
            if term or trunc:
                break
        end = env.sim.data.qpos[:3]
        rows.append({'episode': ep, 'reward': round(tot, 2),
                     'progressM': round(float(start[1] - end[1]), 3),
                     'climbM': round(float(end[2] - start[2]), 3),
                     'fallen': bool(env.sim.fallen), 'steps': steps})
    print(json.dumps(rows, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name in ('train', 'record', 'evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--stairs', action='store_true')
        p.add_argument('--rise', type=float, default=.08)
        p.add_argument('--tread', type=float, default=.20)
        p.add_argument('--steps', type=int, default=5)
        p.add_argument('--target-speed', type=float, default=.09)
        if name == 'train':
            p.add_argument('--timesteps', type=int, default=500000)
            p.add_argument('--envs', type=int, default=10)
            p.add_argument('--output', default=str(ROOT / 'runs' / 'ppo-flat-r1'))
            p.set_defaults(func=train)
        elif name == 'record':
            p.add_argument('--model', required=True)
            p.add_argument('--output', required=True)
            p.add_argument('--seconds', type=float, default=12.)
            p.add_argument('--fps', type=int, default=30)
            p.add_argument('--width', type=int, default=640)
            p.add_argument('--height', type=int, default=352)
            p.add_argument('--camera', choices=('fixed', 'tracking'), default='tracking')
            p.set_defaults(func=record)
        else:
            p.add_argument('--model', required=True)
            p.add_argument('--episodes', type=int, default=5)
            p.add_argument('--seed', type=int, default=9000)
            p.set_defaults(func=evaluate)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
