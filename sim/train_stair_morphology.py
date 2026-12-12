"""Joint gait and morphology search for a six-foot, two-hand stair climber."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from terrain_gait import STAGE_DEFAULT, STAGE_HIGH, STAGE_LOW, STAGE_NAMES, STAGE_SCALE
from train_stairs import LOWER, StairEnv


ROOT = Path(__file__).resolve().parent
DEFAULT_POLICY = ROOT.parent / "seeds" / "spider-11step-eightleg-gap20-train-1801.json"

_POOL = {}


def _pool_init(kwargs, warm):
    _POOL['env'] = StairEnv(**kwargs)
    _POOL['warm'] = warm


def _pool_score(candidate):
    return score_candidate(_POOL['env'], candidate, warm=_POOL['warm'])


def apply_morphology(env, morph, refresh_const=True):
    if getattr(env, 'real_quad', False):
        # Real-quadruped morphology: the 7th-slot vector is repurposed as
        # (thigh, shank, lateral mount offset, unused, counterweight_x,
        # unused, unused) — there are no arms to morph.
        env.set_morphology(leg_upper_length=morph[0], leg_lower_length=morph[1],
                           mount_dy=morph[2], foot_length=morph[3],
                           counterweight_x=morph[4],
                           refresh_const=refresh_const)
        return
    if getattr(env, 'ankle_feet', False):
        # Six 4-joint legs have no arms: morph[0]/[1] drive the ankle
        # pitch bias and torso-pitch compensation gain instead.
        env.set_morphology(ankle_bias=morph[0], ankle_pitch_gain=morph[1],
                           counterweight_x=morph[4], refresh_const=refresh_const)
        return
    env.set_morphology(upper_leg_z=morph[0], upper_leg_x=morph[1],
                       arm_upper_length=morph[2], arm_lower_length=morph[3],
                       counterweight_x=morph[4], hand_pose=(morph[5], morph[6]),
                       refresh_const=refresh_const)


def score_candidate(env, candidate, record_path=None, warm=None):
    gait = candidate[:len(STAGE_NAMES)]
    morph = candidate[-7:]
    old_path = env.record_path
    if record_path is not None:
        from video_sink import place_video
        env.record_path = place_video(record_path)
    if warm is None:
        apply_morphology(env, morph)
        score, info = env.rollout(gait, terrain=True)
    else:
        segments = warm if isinstance(warm, list) else [warm]
        morphs = [segment[1] for segment in segments] + [morph]
        apply_morphology(env, morphs[0])
        chain = [(segment[0], segment[2], segment[3] if len(segment) > 3 else None)
                 for segment in segments]

        def handoff(index):
            apply_morphology(env, morphs[index], refresh_const=False)

        score, info = env.rollout(gait, terrain=True, warm=chain, handoff=handoff)
    env.record_path = old_path
    return score, info


def _real_morph(morphology):
    # Physical-quadruped slots: thigh/shank CAD defaults, zero mount offset,
    # three frozen slots, counterweight carries over when recorded.
    return np.array([morphology.get('leg_upper_m', .110),
                     morphology.get('leg_lower_m', .220),
                     morphology.get('mount_dy_m', 0.),
                     morphology.get('foot_half_m', .027),
                     morphology.get('counterweight_x_m', 0.),
                     0., 0.])


def load_warm(path, real_quad=False):
    result = json.loads(Path(path).read_text(encoding='utf-8'))
    params = np.asarray(result['parameters'], dtype=float)
    if params.shape != (len(STAGE_NAMES),):
        raise ValueError(f"Warm policy must have {len(STAGE_NAMES)} staged gait parameters")
    morphology = result.get('morphology', {})
    if real_quad:
        morph = _real_morph(morphology)
    else:
        morph = np.array([morphology.get('arm_mount_z_m', .08),
                          morphology.get('arm_mount_x_m', .118),
                          morphology.get('arm_upper_length_m', .22),
                          morphology.get('arm_lower_length_m', .42),
                          morphology.get('counterweight_x_m', 0.),
                          morphology.get('hand_hip_rad', -.55),
                          morphology.get('hand_knee_rad', .45)])
    # Only tail_step_levels is trustworthy: legacy JSONs record a stale
    # step_levels=3 that does not match the sl2 env they were trained under.
    step_levels = result.get('tail_step_levels')
    return params, morph, step_levels


def load_seed(path, real_quad=False):
    result = json.loads(Path(path).read_text(encoding='utf-8'))
    gait = np.asarray(result['parameters'], dtype=float)
    if gait.shape != (len(STAGE_NAMES),):
        raise ValueError(f"Seed policy must have {len(STAGE_NAMES)} staged gait parameters")
    morphology = result.get('morphology', {})
    if real_quad:
        initial = np.concatenate((gait, _real_morph(morphology)))
    else:
        initial = np.concatenate((gait, [morphology.get('arm_mount_z_m', .08),
                                         morphology.get('arm_mount_x_m', .118),
                                         morphology.get('arm_upper_length_m', .22),
                                         morphology.get('arm_lower_length_m', .42),
                                         morphology.get('counterweight_x_m', 0.),
                                         morphology.get('hand_hip_rad', -.55),
                                         morphology.get('hand_knee_rad', .45)]))
    return result, initial


def _morph_dict(candidate, real_quad):
    if real_quad:
        return {'leg_upper_m': float(candidate[-7]),
                'leg_lower_m': float(candidate[-6]),
                'mount_dy_m': float(candidate[-5]),
                'foot_half_m': float(candidate[-4]),
                'counterweight_x_m': float(candidate[-3])}
    return {'arm_mount_z_m': float(candidate[-7]),
            'arm_mount_x_m': float(candidate[-6]),
            'arm_upper_length_m': float(candidate[-5]),
            'arm_lower_length_m': float(candidate[-4]),
            'counterweight_x_m': float(candidate[-3]),
            'hand_hip_rad': float(candidate[-2]),
            'hand_knee_rad': float(candidate[-1])}


def _reach_clean(info):
    """Reject physics-launch exploits and jammed/deformed crawling: any rise
    band crossed implausibly fast, or >12 s of sustained extreme pitch.
    Air-stepping/stall budgets match the master freeze gate so reach
    candidates are not guaranteed probe rejections."""
    info = info or {}
    air = info.get('air_seconds_at_peak')
    if air is None:
        air = info.get('air_seconds', 0.)
    stuck = info.get('stuck_seconds_at_peak')
    if stuck is None:
        stuck = info.get('stuck_seconds', 0.)
    return (info.get('launch_excess_s', 0.) <= 0.5
            and info.get('contort_seconds', 0.) <= 12.
            and air <= 10. and stuck <= 90.)


def train(args):
    started = time.monotonic()
    seed_result, mean = load_seed(args.resume, real_quad=args.real_quad)
    warm = None
    if args.warm_policy:
        warm = [(params, morph, x, step_levels)
                for (params, morph, step_levels), x in
                zip([load_warm(path, real_quad=args.real_quad) for path in args.warm_policy], args.warm_x)]
    if args.real_quad:
        # Thigh .11 / shank .22 / lateral mount offset around CAD, three
        # frozen slots, counterweight keeps its old search range.
        # Bounds are clamped to the spawnable region: a long thigh with a
        # short shank puts the foot anchor outside the support polygon and
        # the model topples at frame 0 regardless of gait (suicide basin).
        low = np.concatenate((STAGE_LOW, [.06, .18, -.02, .02, -.22, 0., 0.]))
        # Counterweight may only move rearward: a forward-shifted CoM tips the
        # quad over its front feet the instant a front leg swings. CEM kept
        # maxing the forward bound to make the nose-dive lunge score better.
        high = np.concatenate((STAGE_HIGH, [.14, .34, .08, .12, .0, 0., 0.]))
        sigma = np.concatenate((STAGE_SCALE*.65,
                                [.015, .03, .015, .02, .075, 0., 0.]))*args.sigma_scale
    else:
        low = np.concatenate((STAGE_LOW, [-.4, 0., .14, .22, -.22, -.9, -.8] if args.ankle_feet else [.02, .0, .14, .22, -.22, -.9, -.8]))
        high = np.concatenate((STAGE_HIGH, [.4, 2., .55, .80, .22, .9, .8] if args.ankle_feet else [.22, .25, .55, .80, .22, .9, .8]))
        sigma = np.concatenate((STAGE_SCALE*.65, [.03, .04, .06, .08, .075, .25, .25]))*args.sigma_scale
    if (args.leg_count == 4 or args.quad_arms) and not args.ankle_feet:
        # A quadruped folds its legs if the body hangs at hexapod stance
        # height, so seed the search in the taller stable regime.
        mean, low, high, sigma = mean.copy(), low.copy(), high.copy(), sigma.copy()
        mean[2] = (float(os.environ.get('HEXAPOD_QUAD_BH_MEAN', '.21')) if args.real_quad
                   else max(mean[2], float(os.environ.get('HEXAPOD_QUAD_BH_MEAN', '.42'))))
        high[2] = (float(os.environ.get('HEXAPOD_QUAD_BH_HIGH', '.30')) if args.real_quad
                   else max(high[2], float(os.environ.get('HEXAPOD_QUAD_BH_HIGH', '.60'))))
        sigma[2] = max(sigma[2], .05)
        # Optional experiment overrides: wider lateral foot spread and a
        # lower body centre for tip-over resistance.
        spread_high = float(os.environ.get('HEXAPOD_QUAD_SPREAD_HIGH', '0'))
        if spread_high:
            high[4] = max(high[4], spread_high)
            mean[4] = min(high[4], max(mean[4], spread_high-.25))
    if args.quad_arms and not args.ankle_feet:
        # Fixed outriggers stay capped at leg length so a hand cannot stretch
        # a body-length ahead and fake support credit; swinging arms are real
        # climbing limbs (steps only credit the four walking legs anyway), so
        # they get full reach to work the third tread.
        cap_u, cap_l = (.40, .80) if args.arm_swing else (.30, .55)
        high[-5] = min(high[-5], cap_u)
        high[-4] = min(high[-4], cap_l)
    rng = np.random.default_rng(args.seed)
    history = []
    env_kwargs = dict(tread=args.tread, rise=args.rise, steps=11, seconds=args.seconds,
                      landing=.6, efforts=(4.4, 8.3, 8.3) if args.real_quad else (6, 20, 20), travel=(1.1, 1.0),
                      low_reach_cap=.80, pitch_limit=args.pitch_limit,
                      open_risers=True, leg_count=(4 if args.real_quad else (6 if args.ankle_feet else args.leg_count)),
                      ankle_feet=args.ankle_feet, tread_gap=.02,
                      counterweight_mass=args.counterweight_mass,
                      horizontal_scale=args.horizontal_scale,
                      level_gate=not args.no_level_gate,
                      contact_gait=args.contact_gait,
                      arm_gait=args.arm_gait and not args.ankle_feet and args.leg_count == 8,
                      quad_arms=args.quad_arms and not args.ankle_feet and args.leg_count == 6 and not args.real_quad,
                      real_quad=args.real_quad,
                      mass_scale=args.mass_scale, servo_kp=args.servo_kp,
                      step_levels=args.step_levels,
                      slope_home=args.slope_home,
                      pitch_servo=args.pitch_servo,
                      hook_feet=args.hook_feet, foot_friction=args.foot_friction,
                      foot_forward=args.foot_forward,
                      upper_length=args.leg_upper, lower_length=args.leg_lower,
                      progress_weight=args.progress_weight,
                      tail_step_levels=args.tail_step_levels,
                      hand_paddle=args.hand_paddle,
                      video_fps=args.video_fps,
                      video_width=args.video_width, video_height=args.video_height,
                      video_views=args.video_views,
                      penetration_penalty=args.penetration_penalty,
                      link_penetration_penalty=args.link_penetration_penalty,
                      stuck_penalty=args.stuck_penalty,
                      pace_penalty=args.pace_penalty,
                      launch_penalty=args.launch_penalty,
                      contort_penalty=args.contort_penalty,
                      air_penalty=args.air_penalty, roll_penalty=args.roll_penalty, pitch_penalty=args.pitch_penalty, start_x=args.start_x,
                      foothold_plan=args.foothold_plan,
                      arm_swing=args.arm_swing,
                      anti_tip=args.anti_tip,
                      touchdown_gate=args.touchdown_gate)
    n_workers = args.workers or max(1, min(10, (os.cpu_count() or 4) - 2))
    pool = None
    if n_workers > 1:
        pool = multiprocessing.Pool(n_workers, initializer=_pool_init,
                                     initargs=(env_kwargs, warm))
    env = StairEnv(**env_kwargs)
    try:
        mean = np.clip(mean, low, high)
        best, best_info = score_candidate(env, mean, warm=warm)
        best_candidate = mean.copy()
        best_reach, best_reach_candidate, best_reach_info = -1., None, None
        if _reach_clean(best_info):
            best_reach = best_info.get('peak_climb_m', best_info.get('peak_progress_m', best_info['progress_m']))
            best_reach_candidate, best_reach_info = mean.copy(), best_info
        for generation in range(args.generations):
            candidates = np.clip(rng.normal(mean, sigma, (args.population, len(mean))), low, high)
            candidates[0] = best_candidate
            if pool is not None:
                results = pool.map(_pool_score, [c.copy() for c in candidates])
                scored = [(value, c.copy(), info)
                          for c, (value, info) in zip(candidates, results)]
            else:
                scored = []
                for candidate in candidates:
                    value, info = score_candidate(env, candidate, warm=warm)
                    scored.append((value, candidate.copy(), info))
            scored.sort(key=lambda row: row[0], reverse=True)
            elite_count = max(2, args.population//4)
            elites = np.asarray([row[1] for row in scored[:elite_count]])
            mean = .35*mean + .65*np.mean(elites, axis=0)
            sigma = np.maximum(sigma*.72, np.std(elites, axis=0)+np.concatenate((STAGE_SCALE*.06, [.003, .004, .008, .01, .008, .04, .04])))
            if scored[0][0] > best:
                best, best_candidate, best_info = scored[0]
            clean_rows = [row for row in scored if _reach_clean(row[2])]
            if clean_rows:
                reach = max(row[2].get('peak_climb_m', row[2].get('peak_progress_m', row[2]['progress_m'])) for row in clean_rows)
                reach_row = max(clean_rows, key=lambda row: row[2].get('peak_climb_m', row[2].get('peak_progress_m', row[2]['progress_m'])))
                if reach > best_reach:
                    best_reach, best_reach_candidate, best_reach_info = reach, reach_row[1].copy(), reach_row[2]
            history.append({'generation': generation+1, 'best_score': round(float(scored[0][0]), 4),
                            'best_info': scored[0][2], 'best_morphology': scored[0][1][-7:].tolist(),
                            'elite_mean_score': round(float(np.mean([row[0] for row in scored[:elite_count]])), 4)})
            print(json.dumps(history[-1]), flush=True)

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result = dict(seed_result)
        result.update({
            'score': round(float(best), 4), 'parameters': best_candidate[:len(STAGE_NAMES)].tolist(),
            'parameter_names': list(STAGE_NAMES), 'controller': 'terrain', 'staged': True,
            'leg_count': 6 if args.ankle_feet else args.leg_count,
            'leg_layout': ('six four-joint legs' if args.ankle_feet else
                           'six feet and two hands' if args.leg_count == 8 else
                           'quadruped plus two arm outriggers' if args.quad_arms else 'six feet'),
            'quad_arms': bool(args.quad_arms),
            'real_quad': bool(args.real_quad),
            'counterweight_mass_kg_assumed': args.counterweight_mass,
            'horizontal_scale': args.horizontal_scale,
            'level_gate': not args.no_level_gate,
            'contact_gait': args.contact_gait,
            'arm_gait': args.arm_gait,
            'pitch_limit_rad': args.pitch_limit,
            'progress_weight': args.progress_weight,
            'tail_step_levels': args.tail_step_levels,
            'warm_policy': args.warm_policy,
            'warm_x_m': args.warm_x if args.warm_policy else None,
            'morphology': _morph_dict(best_candidate, args.real_quad),
            'training': {'method': 'joint diagonal CEM gait and morphology search',
                         'seed': args.seed, 'generations': args.generations,
                         'population': args.population, 'seconds_per_rollout': args.seconds,
                         'wall_seconds': round(time.monotonic()-started, 2),
                         'terrain': {'rise_m': args.rise, 'tread_m': args.tread, 'gap_m': .02,
                                     'open_risers': True, 'steps': 11},
                         'caveat': 'Simulation search only; geometry, mass and gap assumptions need hardware measurement.'},
            'history': history, 'best_training_rollout': best_info,
            'best_reach': ({'peak_climb_m': best_reach_info.get('peak_climb_m', best_reach_info.get('peak_progress_m', best_reach_info['progress_m'])),
                           'peak_progress_m': best_reach_info.get('peak_progress_m', best_reach_info['progress_m']),
                           'progress_m': best_reach_info['progress_m'],
                           'max_supported_step': best_reach_info['max_supported_step'],
                           'parameters': best_reach_candidate[:len(STAGE_NAMES)].tolist(),
                           'morphology': _morph_dict(best_reach_candidate, args.real_quad)}
                         if best_reach_info is not None else None),
        })
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        eval_env = StairEnv(**dict(env_kwargs, seconds=args.eval_seconds))
        try:
            trials = [score_candidate(eval_env, best_candidate, warm=warm)[1]
                      for _ in range(args.trials)]
        finally:
            eval_env.close()
        required_progress = (-args.start_x) + 10*(args.tread+.02) + args.tread + .15
        result['evaluation'] = {'seconds': args.eval_seconds, 'trials': trials,
                                'success_rate': sum(t['success'] for t in trials)/len(trials)}
        result['repeat_trials'] = trials
        result['support_success_rate'] = result['evaluation']['success_rate']
        result['full_traverse_rate'] = sum(
            t['progress_m'] >= required_progress and not t['fallen'] for t in trials
        )/len(trials)
        result['required_progress_m'] = round(required_progress, 3)
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        video = Path(args.video) if args.video else output.with_suffix('.mp4')
        video.parent.mkdir(parents=True, exist_ok=True)
        video_env = StairEnv(**dict(env_kwargs, seconds=args.video_seconds,
                                    record_path=str(video)))
        try:
            score, info = score_candidate(video_env, best_candidate, str(video), warm=warm)
        finally:
            video_env.close()
        result['video'] = str(video.resolve())
        result['video_rollout'] = {'score': round(float(score), 4), **info}
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        if best_reach_candidate is not None and not np.array_equal(best_reach_candidate, best_candidate):
            reach_video = video.with_name(f'{video.stem}-reach{video.suffix}')
            reach_env = StairEnv(**dict(env_kwargs, seconds=args.video_seconds,
                                        record_path=str(reach_video)))
            try:
                rscore, rinfo = score_candidate(reach_env, best_reach_candidate,
                                                str(reach_video), warm=warm)
            finally:
                reach_env.close()
            result['reach_video'] = str(reach_video.resolve())
            result['reach_video_rollout'] = {'score': round(float(rscore), 4), **rinfo}
            output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps({'policy': str(output.resolve()), 'video': str(video.resolve()),
                          'morphology': result['morphology'], 'evaluation': result['evaluation'],
                          'video_rollout': result['video_rollout']}, indent=2))
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warm-policy', action='append', help='champion policy JSON that climbs the approach prefix; repeat to chain relays, the candidate takes over past the last --warm-x')
    parser.add_argument('--warm-x', type=float, nargs='+', default=None, help='base x handoff positions, one per --warm-policy (default 0.3)')
    parser.add_argument('--resume', default=str(DEFAULT_POLICY))
    parser.add_argument('--counterweight-mass', type=float, default=.5)
    parser.add_argument('--horizontal-scale', type=float, default=1.)
    parser.add_argument('--no-level-gate', action='store_true', help='disable the follower-pair level gate that deadlocks when rear feet cannot reach the first tread')
    parser.add_argument('--contact-gait', action='store_true', help='place swing feet from measured positions instead of planned targets')
    parser.add_argument('--sigma-scale', type=float, default=1., help='multiply the initial CEM exploration sigma')
    parser.add_argument('--mass-scale', type=float, default=1.)
    parser.add_argument('--servo-kp', type=float, default=30.)
    parser.add_argument('--step-levels', type=int, default=1)
    parser.add_argument('--tail-step-levels', type=int, default=0, help='override step_levels only while the last (candidate) chain segment is active; warm prefixes keep --step-levels')
    parser.add_argument('--pitch-limit', type=float, default=1.05, help='body pitch reference clamp; fall threshold is pitch_limit+0.15 rad')
    parser.add_argument('--slope-home', action='store_true', help='shift foot home targets with body pitch')
    parser.add_argument('--pitch-servo', action='store_true', help='articulated chassis pitch joint with PD stabilizer')
    parser.add_argument('--hook-feet', action='store_true', help='toe hooks for stair edges')
    parser.add_argument('--hand-paddle', action='store_true', help='flat paddle hand geom instead of sphere (less stair clipping)')
    parser.add_argument('--foot-friction', type=float, default=1.1)
    parser.add_argument('--foot-forward', type=float, default=0.)
    parser.add_argument('--leg-upper', type=float, default=.22)
    parser.add_argument('--leg-lower', type=float, default=.42)
    parser.add_argument('--progress-weight', type=float, default=1., help='scale distance terms in the terrain score so CEM prioritizes forward reach')
    parser.add_argument('--ankle-feet', action='store_true', help='six legs with four joints each (yaw/hip/knee/ankle), no hands')
    parser.add_argument('--leg-count', type=int, choices=(4, 6, 8), default=8,
                        help='leg count for non-ankle builds; 6 = six 3-joint legs, no hands (18 servos)')
    parser.add_argument('--arm-gait', action='store_true', help='drive the two hands with the terrain gait instead of a fixed pose')
    parser.add_argument('--quad-arms', action='store_true', help='leg-count 6 layout: four walking legs plus two arm outriggers (18 servos)')
    parser.add_argument('--foothold-plan', action='store_true', help='snap swing foot targets fully inside the target tread landing interval')
    parser.add_argument('--arm-swing', action='store_true', help='quad_arms: swing both arms together once per leg cycle instead of holding a fixed pose')
    parser.add_argument('--anti-tip', action='store_true', help='passive side skid rails arrest roll at small angles')
    parser.add_argument('--touchdown-gate', action='store_true', help='swing slot cannot end until its foot establishes contact')
    parser.add_argument('--real-quad', action='store_true', help='match the physical quadruped.f3d.json geometry (4 legs, 110/220 mm limbs, 140x150 chassis)')
    parser.add_argument('--rise', type=float, default=.25, help='stair riser height in metres')
    parser.add_argument('--tread', type=float, default=.18, help='stair tread depth in metres')
    parser.add_argument('--seconds', type=float, default=12.)
    parser.add_argument('--generations', type=int, default=5)
    parser.add_argument('--population', type=int, default=12)
    parser.add_argument('--workers', type=int, default=0, help='parallel candidate eval processes (0 = auto, up to 10)')
    parser.add_argument('--seed', type=int, default=805)
    parser.add_argument('--eval-seconds', type=float, default=120.)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--video-seconds', type=float, default=60.)
    parser.add_argument('--video-fps', type=float, default=15., help='recorded video frame rate')
    parser.add_argument('--video-width', type=int, default=640, help='per-view video width in pixels')
    parser.add_argument('--video-height', type=int, default=720, help='per-view video height in pixels')
    parser.add_argument('--video-views', type=int, default=2, help='1 = overview only, 2 = overview+tracking')
    parser.add_argument('--penetration-penalty', type=float, default=0.,
                        help='score deduction per metre of max appendage-slab penetration')
    parser.add_argument('--link-penetration-penalty', type=float, default=None,
                        help='score deduction per metre of max link/joint-slab penetration '
                             '(defaults to --penetration-penalty)')
    parser.add_argument('--stuck-penalty', type=float, default=0.,
                        help='score deduction per second of stalled crawling')
    parser.add_argument('--pace-penalty', type=float, default=0.,
                        help='per-second penalty for stair crossings slower than 2x the median step time')
    parser.add_argument('--launch-penalty', type=float, default=0.,
                        help='per-second penalty for impossible fast rise crossings (<2s per 0.25m rise = physics launch exploit)')
    parser.add_argument('--contort-penalty', type=float, default=0.,
                        help='per-second penalty for sustained extreme body pitch (>0.8 rad) while climbing')
    parser.add_argument('--air-penalty', type=float, default=0.,
                        help='per-second penalty for stance legs with no ground/step contact (air stepping)')
    parser.add_argument('--roll-penalty', type=float, default=0.,
                        help='per-second penalty for sustained |roll|>0.35 rad while climbing (anti side-flip)')
    parser.add_argument('--pitch-penalty', type=float, default=0.,
                        help='per-second penalty for sustained |pitch|>0.7 rad while climbing (anti nose-plant/rear)')
    parser.add_argument('--start-x', type=float, default=-.45, help='world-x spawn offset; progress metrics stay spawn-relative')
    parser.add_argument('--output', default=str(ROOT/'runs'/'spider-11step-eightleg-morphology-trained.json'))
    parser.add_argument('--video')
    args = parser.parse_args()
    if args.warm_policy:
        if args.warm_x is None:
            if len(args.warm_policy) > 1:
                parser.error('multiple --warm-policy need explicit --warm-x positions')
            args.warm_x = [.3]
        elif len(args.warm_x) != len(args.warm_policy):
            parser.error('expected one --warm-x per --warm-policy')
    if args.counterweight_mass < 0 or args.generations < 0 or args.population < 4 or args.trials < 1 or not .6 <= args.horizontal_scale <= 1.1 or args.sigma_scale <= 0:
        parser.error('mass must be nonnegative, generations nonnegative, trials positive, population at least 4, and horizontal scale within 0.6-1.1')
    train(args)


if __name__ == '__main__':
    main()
