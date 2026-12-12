"""MuJoCo stair-climbing gait search for the 18-servo hexapod concept.

Coordinates are metres. Current stairs: 0.25 m rise, 0.18 m tread,
open risers. Two adjacent treads span 0.36 m, with no horizontal gap.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import time
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
from terrain_gait import StagedTerrainGait, STAGE_NAMES, STAGE_DEFAULT, STAGE_MEAN, STAGE_SCALE, STAGE_LOW, STAGE_HIGH, TerrainGait, NAMES as TERRAIN_NAMES, MEAN as TERRAIN_MEAN, SCALE as TERRAIN_SCALE, LOW as TERRAIN_LOW, HIGH as TERRAIN_HIGH


ROOT = Path(__file__).resolve().parent
CAD_LEGS = ((-.130, -.118, -2.55, -1), (-.132, 0, math.pi, -1), (-.130, .118, 2.55, -1),
            (.130, -.118, -.59, 1), (.132, 0, 0, 1), (.130, .118, .59, 1))
# Rotate the CAD's forward (-Y) axis to world +X so the stair run stays easy to inspect.
LEGS = tuple((-y, x, yaw + math.pi / 2, side) for x, y, yaw, side in CAD_LEGS)
def leg_layout(leg_count, upper_leg_z=.08, upper_leg_x=.118,
               arm_upper_length=.22, arm_lower_length=.42, quad_arms=False):
    lower = tuple((*leg, 0., None, None) for leg in LEGS)
    if leg_count == 4:
        # Quadruped: front station pair (LEGS 0,3) + rear station pair
        # (LEGS 2,5); the middle station is dropped. New order: 0,1 front;
        # 2,3 rear.
        return (lower[0], lower[3], lower[2], lower[5])
    upper = tuple((upper_leg_x, side*.132, side*(math.pi/2-5.*upper_leg_x), side, upper_leg_z)
                  + (arm_upper_length, arm_lower_length) for side in (-1, 1))
    if leg_count == 6 and quad_arms:
        # 18-servo quadruped + two arm outriggers: limbs 0-3 keep the quad
        # stations, limbs 4,5 mount on the upper deck as arms.
        return (lower[0], lower[3], lower[2], lower[5]) + upper
    if leg_count == 6:
        return lower
    return lower + upper


# Physical quadruped (quadruped.f3d.json): mounts +-87 fore-aft / +-90
# lateral mm, 45 deg diagonal yaw, no arms.
REAL_QUAD = ((.087, -.090, -math.pi / 4, -1, 0., None, None),
             (.087, .090, math.pi / 4, 1, 0., None, None),
             (-.087, -.090, -3 * math.pi / 4, -1, 0., None, None),
             (-.087, .090, 3 * math.pi / 4, 1, 0., None, None))
EIGHT_LEGS = leg_layout(8)
UPPER = 0.175
LOWER_HORIZONTAL, LOWER_VERTICAL = 0.147, -0.263
LOWER = math.hypot(LOWER_HORIZONTAL, LOWER_VERTICAL)
BODY_Z = 0.245
TRACE_EVERY = int(os.environ.get('HEXAPOD_TRACE_EVERY', '334'))
START_X = -0.45


def _capsule_frame(p0, p1, radius):
    """geom_pos/quat/size placing a MuJoCo capsule along p0->p1 in body frame."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    half = float(np.linalg.norm(d)) / 2
    direction = d / max(2 * half, 1e-9)
    axis = np.cross([0., 0., 1.], direction)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        quat = np.array([1., 0., 0., 0.])
    else:
        angle = math.acos(float(np.clip(direction[2], -1., 1.)))
        quat = np.empty(4)
        mujoco.mju_axisAngle2Quat(quat, axis / norm, angle)
    return (p0 + p1) / 2, quat, np.array([radius, half, 0.])


def _hull2d(points):
    """Monotonic-chain convex hull of (x, y) points; returns hull vertices."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def xml_model(tread: float, rise: float, steps: int, landing: float = 0., efforts: tuple = (6, 15, 15), travel: tuple = (.9, .8), mass_scale: float = 1., open_risers: bool = False, foot_friction: float = 1.1, servo_kp: float = 30., hook_feet: bool = False, upper_length: float = .175, lower_length: float = LOWER, summit_gait: bool = False, contact_gait: bool = False, rear_home_scale: float = .7, slope_home: bool = False, horizontal_scale: float = 1., foot_forward: float = 0., legs_config=None, tread_gap: float = 0., counterweight_mass: float = 0., pitch_servo: bool = False, hand_paddle: bool = False, ankle_feet: bool = False, foot_shape: str = 'sphere', anti_tip: bool = False,
          real_quad: bool = False, body_z: float = BODY_Z) -> str:
    if legs_config is None:
        legs_config = leg_layout(6)
    upper = upper_length*horizontal_scale
    terr_aff = ' conaffinity="3"' if anti_tip else ''
    terrain = [f'<geom name="ground" type="plane" size="20 5 .1" pos="0 0 -.02" rgba=".42 .45 .43 1"{terr_aff}/>']
    spacing = tread + tread_gap
    for i in range(steps):
        x0 = i * spacing
        z = (i + 1) * rise
        length = tread + (landing if i == steps-1 else 0.)
        # 20 mm board thickness is an unmeasured modelling assumption.
        thickness = min(.02, rise) if open_risers else z
        terrain.append(f'<geom name="step{i}" type="box" pos="{x0+length/2:.4f} 0 {z-thickness/2:.4f}" size="{length/2:.4f} 1.2 {thickness/2:.4f}" rgba=".62 .64 .61 1"{terr_aff}/>')
    legs = []
    for i, (x, y, yaw_home, side, z_offset, arm_upper, arm_lower) in enumerate(legs_config):
        x, y = x*horizontal_scale, y
        leg_upper = arm_upper if arm_upper is not None else upper_length
        leg_lower = arm_lower if arm_lower is not None else lower_length
        if real_quad:
            leg_lower_horizontal = .36 * leg_lower * horizontal_scale
            leg_lower_vertical = -.93 * leg_lower
        else:
            leg_lower_horizontal = LOWER_HORIZONTAL * leg_lower / LOWER * horizontal_scale
            leg_lower_vertical = LOWER_VERTICAL * leg_lower / LOWER
        contact_name = f'hand{i}' if arm_upper is not None else f'foot{i}'
        arm_strut = arm_vis_upper = arm_vis_lower = ''
        if arm_upper is not None:
            s_pos, s_quat, s_size = _capsule_frame((.015, 0., .025),
                                                 (.060*horizontal_scale-.015, 0., .050), .02)
            sp = ' '.join(f'{v:.5f}' for v in s_pos)
            sq = ' '.join(f'{v:.5f}' for v in s_quat)
            ss = ' '.join(f'{v:.5f}' for v in s_size)
            arm_strut = (f'<geom name="arm_strut{i}" type="capsule" pos="{sp}" quat="{sq}" '
                         f'size="{ss}" mass="0" contype="0" conaffinity="0" rgba=".45 .45 .48 1"/>')
            vu_pos, vu_quat, vu_size = _capsule_frame(
                (0., 0., 0.), (leg_upper*horizontal_scale, 0., .041), .022)
            vl_pos, vl_quat, vl_size = _capsule_frame(
                (0., 0., 0.), (leg_lower_horizontal, 0., leg_lower_vertical), .018)
            def _vis(tag, pos, quat, size, rgba):
                p = ' '.join(f'{v:.5f}' for v in pos)
                q = ' '.join(f'{v:.5f}' for v in quat)
                s = ' '.join(f'{v:.5f}' for v in size)
                return (f'<geom name="{tag}" type="capsule" pos="{p}" quat="{q}" size="{s}" '
                        f'mass="0" contype="0" conaffinity="0" rgba="{rgba}"/>')
            arm_vis_upper = _vis(f'arm_vis_upper{i}', vu_pos, vu_quat, vu_size, '.25 .31 .36 1')
            arm_vis_lower = _vis(f'arm_vis_lower{i}', vl_pos, vl_quat, vl_size, '.32 .38 .42 1')
        def _foot_geoms(fx, fy, fz):
            pos = f'{fx:.5f} {fy:.5f} {fz:.5f}'
            rgba = '.89 .60 .18 1' if arm_upper is not None else '.18 .22 .21 1'
            if arm_upper is not None and hand_paddle:
                contact = (f'<geom name="{contact_name}" type="box" pos="{pos}" '
                           f'size=".026 .015 .011" mass=".05" friction="{foot_friction:.3g} .02 .002" '
                           f'rgba="{rgba}"/>')
            elif foot_shape == 'point' and arm_upper is None:
                # Sleek spheroid foot aligned with the shin: narrow contact
                # patch that can hook tread edges without ball-wedging.
                import math as _m
                dx, dz = leg_lower_horizontal, leg_lower_vertical
                alpha = _m.atan2(dx, dz)
                contact = (f'<geom name="{contact_name}" type="ellipsoid" pos="{pos}" '
                           f'euler="0 {alpha:.5f} 0" size=".016 .016 .034" mass=".05" '
                           f'friction="{foot_friction:.3g} .02 .002" '
                           f'rgba="{rgba}"/>')
            elif real_quad and arm_upper is None:
                # Printed 54 x 42 mm sole plate with tread ribs.
                contact = (f'<geom name="{contact_name}" type="box" pos="{fx:.5f} {fy:.5f} {fz-.006:.5f}" '
                           f'size=".027 .021 .006" mass=".02" '
                           f'friction="{foot_friction:.3g} .02 .002" '
                           f'rgba="{rgba}"/>')
            elif foot_shape == 'flat' and arm_upper is None:
                # Low wide pad: bottom face roughly matches the old sphere's
                # contact plane; tilts with the shank like any rigid foot.
                contact = (f'<geom name="{contact_name}" type="box" pos="{fx:.5f} {fy:.5f} {fz-.022:.5f}" '
                           f'size=".030 .030 .010" mass=".05" '
                           f'friction="{foot_friction:.3g} .02 .002" '
                           f'rgba="{rgba}"/>')
            else:
                size = '.038' if arm_upper is not None else '.032'
                contact = (f'<geom name="{contact_name}" type="sphere" pos="{pos}" '
                           f'size="{size}" mass=".05" '
                           f'friction="{foot_friction:.3g} .02 .002" '
                           f'rgba="{rgba}"/>')
            pad = (f'<geom name="foot_pad{i}" type="capsule" fromto="{pos} {fx+foot_forward:.5f} {fy:.5f} {fz:.5f}" size=".022" mass=".02" friction="{foot_friction:.3g} .02 .002" rgba=".18 .22 .21 1"/>'
                   if foot_forward > 0 and arm_upper is None else '')
            # Real-quad claw: a rounded lip flush with the sole's front edge —
            # the flat plate bears weight and the lip snags slab edges. The
            # legacy hook dangles 40 mm below the sole of sphere feet.
            toe = ('<geom name="toe%d" type="sphere" pos="%.5f 0 %.5f" size=".012" mass=".01" friction="%s .02 .002" rgba=".30 .30 .32 1"/>'
                   % (i, fx+.026, fz-(.0 if real_quad else .040), '%.3g' % foot_friction) if hook_feet and arm_upper is None else '')
            return contact + pad + toe
        if ankle_feet:
            # The ankle pivot sits 20 mm behind and 15 mm above the old foot
            # centre so pitch rotation lever-arms the contact patch.
            ax, az = leg_lower_horizontal-.02, leg_lower_vertical+.015
            distal = (f'<body name="leg{i}_ankle" pos="{ax:.5f} 0 {az:.5f}">'
                      f'<joint name="leg{i}_ankle_j" type="hinge" axis="0 1 0" range="-.6 .6" damping=".4"/>'
                      f'<geom type="capsule" fromto="0 0 0 .02 0 -.015" size=".012" mass=".03" rgba=".30 .30 .32 1"/>'
                      + _foot_geoms(.02, 0., -.015) + '</body>')
        else:
            distal = _foot_geoms(leg_lower_horizontal, 0., leg_lower_vertical)
        legs.append(f'''
        <body name="leg{i}_yaw" pos="{x} {y} {-.051+z_offset:.5f}" euler="0 0 {yaw_home:.5f}">
          <joint name="leg{i}_yaw_j" type="hinge" axis="0 0 1" range="-.9 .9" damping=".35"/>
          <geom type="box" size=".024 .018 .023" mass="{.04 if real_quad else .07}" rgba=".82 .36 .13 1"/>{arm_strut}
          <body name="leg{i}_upper" pos="{.060*horizontal_scale:.5f} 0 .056">
            <joint name="leg{i}_hip_j" type="hinge" axis="0 1 0" range="{-1.326 if real_quad else -travel[0]} {.244 if real_quad else travel[0]}" damping=".55"/>
            <geom type="box" size=".024 .018 .023" mass=".07" rgba=".82 .36 .13 1"/>
            <geom type="capsule" fromto="0 0 0 {leg_upper*horizontal_scale:.5f} 0 .04100" size=".022" mass="{.10 if real_quad else .18}" rgba="{'.25 .31 .36 0' if arm_upper is not None else '.25 .31 .36 1'}"/>{arm_vis_upper}
            <body name="leg{i}_lower" pos="{leg_upper*horizontal_scale:.5f} 0 .04100">
              <joint name="leg{i}_knee_j" type="hinge" axis="0 1 0" range="{-travel[1]} {travel[1]}" damping=".5"/>
              <geom type="box" size=".024 .018 .023" mass="{.04 if real_quad else .07}" rgba=".82 .36 .13 1"/>
              <geom type="capsule" fromto="0 0 0 {leg_lower_horizontal:.5f} 0 {leg_lower_vertical:.5f}" size=".018" mass="{.13 if real_quad else .23}" rgba="{'.32 .38 .42 0' if arm_upper is not None else '.32 .38 .42 1'}"/>{arm_vis_lower}
              {distal}
            </body>
          </body>
        </body>''')
    actuators = []
    if real_quad:
        joint_specs = [("yaw", efforts[0], .9), ("hip", efforts[1], (-1.326, .244)), ("knee", efforts[2], travel[1])]
    else:
        joint_specs = [("yaw", efforts[0], .9), ("hip", efforts[1], travel[0]), ("knee", efforts[2], travel[1])]
    if ankle_feet:
        joint_specs.append(("ankle", min(12., .6*efforts[2]), .6))
    for i in range(len(legs_config)):
        for joint, effort, span in joint_specs:
            span_txt = (f'{-span[1]} {span[0]}' if isinstance(span, tuple)
                        else f'{-span} {span}')
            actuators.append(f'<position name="leg{i}_{joint}_servo" joint="leg{i}_{joint}_j" kp="{servo_kp:.3g}" kv="2.5" ctrlrange="{span_txt}" forcerange="{-effort} {effort}"/>')
    arm_mounts = ''.join(
        f'<geom type="box" pos="{x*horizontal_scale:.5f} {side*.106:.5f} {-.051+z_offset:.5f}" '
        f'size=".045 .028 .022" mass="0" contype="0" conaffinity="0" rgba=".45 .45 .48 1"/>'
        for x, y, yaw_home, side, z_offset, arm_upper, arm_lower in legs_config
        if arm_upper is not None)
    counterweight = ''
    if counterweight_mass > 0:
        counterweight = f'<geom name="counterweight_rail" type="box" size=".14 .008 .008" pos="0 0 .055" mass=".08" rgba=".30 .34 .37 1"/><body name="counterweight_carriage" pos="0 0 .055"><joint name="counterweight_slide" type="slide" axis="1 0 0" range="-.22 .22" damping="8"/><geom name="counterweight" type="box" size=".04 .03 .006" mass="{counterweight_mass:.4g}" rgba=".82 .36 .13 1"/></body>'
        actuators.append('<position name="counterweight_servo" joint="counterweight_slide" kp="500" kv="20" ctrlrange="-.22 .22" forcerange="-35 35"/>')
    if real_quad:
        chassis_geoms = ('<geom name="chassis" type="box" size=".070 .075 .030" mass="1.6" rgba=".78 .81 .83 1"/>'
                         '<geom type="box" size=".040 .045 .050" pos="-.015 0 .080" mass=".10" rgba=".19 .48 .62 1"/>'
                         '<geom type="cylinder" size=".045 .025" pos="-.042 0 .150" mass=".05" rgba=".82 .36 .13 1"/>')
    else:
        chassis_geoms = (f'<geom name="chassis" type="box" size="{(.22 if len(legs_config) == 8 else .185)*horizontal_scale:.5f} .10 .035" mass="4.2" rgba=".78 .81 .83 1"/>'
                     '<geom type="box" size=".045 .018 .025" pos=".04 0 .095" mass=".02" rgba=".19 .48 .62 1"/>'
                         '<geom type="box" size=".03 .03 .025" pos=".04 0 .13" mass=".01" rgba=".82 .36 .13 1"/>')
    if anti_tip:
        # Passive roll cage: side rails + front chin + rear tail.  Tips hang
        # ~7 cm above the foot plane upright so roll/pitch arrests near
        # 15-25 deg; every rail end is upturned like a ski nose so it rides
        # up risers instead of spearing them.  Contact bits 2/2 + terrain
        # conaffinity 3 keep the cage terrain-only (limbs pass through).
        SK = 'contype="2" conaffinity="2" friction=".3 .02 .002" rgba=".85 .55 .15 1"'
        hx = .16*horizontal_scale
        cage = ''.join(
            f'<geom name="skid_post{s}f" type="capsule" fromto="{.11*horizontal_scale:.5f} {sd*.10:.5f} -.03 {.14*horizontal_scale:.5f} {sd*.28:.5f} -.44" size=".013" mass=".08" {SK}/>'
            f'<geom name="skid_post{s}r" type="capsule" fromto="{-.11*horizontal_scale:.5f} {sd*.10:.5f} -.03 {-.14*horizontal_scale:.5f} {sd*.28:.5f} -.44" size=".013" mass=".08" {SK}/>'
            f'<geom name="skid_rail{s}" type="capsule" fromto="{-hx:.5f} {sd*.28:.5f} -.44 {hx:.5f} {sd*.28:.5f} -.44" size=".016" mass=".12" {SK}/>'
            f'<geom name="skid_nose{s}f" type="capsule" fromto="{hx:.5f} {sd*.28:.5f} -.44 {hx+.07:.5f} {sd*.28:.5f} -.35" size=".014" mass=".04" {SK}/>'
            f'<geom name="skid_nose{s}r" type="capsule" fromto="{-hx:.5f} {sd*.28:.5f} -.44 {-hx-.07:.5f} {sd*.28:.5f} -.35" size=".014" mass=".04" {SK}/>'
            for s, sd in (('l', 1.), ('r', -1.)))
        cage += (
            f'<geom name="skid_chin" type="capsule" fromto="{.10*horizontal_scale:.5f} 0 -.03 {.26:.5f} 0 -.44" size=".015" mass=".10" {SK}/>'
            f'<geom name="skid_chin_nose" type="capsule" fromto="{.26:.5f} 0 -.44 {.33:.5f} 0 -.35" size=".014" mass=".04" {SK}/>'
            f'<geom name="skid_tail" type="capsule" fromto="{-.10*horizontal_scale:.5f} 0 -.03 {-.26:.5f} 0 -.44" size=".015" mass=".10" {SK}/>'
            f'<geom name="skid_tail_nose" type="capsule" fromto="{-.26:.5f} 0 -.44 {-.33:.5f} 0 -.35" size=".014" mass=".04" {SK}/>')
        chassis_geoms += cage
    if pitch_servo:
        chassis_geoms = ('<body name="chassis_pitch" pos="0 0 0"><joint name="chassis_pitch_j" type="hinge" axis="0 1 0" range="-.55 .55" damping=".6"/>'
                         + chassis_geoms + '</body>')
        actuators.append('<position name="chassis_pitch_servo" joint="chassis_pitch_j" kp="120" kv="6" ctrlrange="-.55 .55" forcerange="-25 25"/>')
    xml = f'''<mujoco model="hexapod_stairs">
      <compiler angle="radian" autolimits="true"/><option timestep=".003" gravity="0 0 -9.81" integrator="implicitfast"/><size njmax="3000" nconmax="1000"/>
      <default><joint armature=".02"/><geom condim="3" friction=".9 .02 .002" solref=".006 1" solimp=".95 .99 .001"/></default>
      <visual><global offwidth="1280" offheight="800"/><quality shadowsize="2048"/><map znear=".01" zfar="30"/></visual>
      <worldbody><light pos="0 -2 5" dir="0 .3 -1" diffuse=".8 .8 .8"/><camera name="overview" pos="-1.6 -2.6 1.5" xyaxes=".86 -.51 0 .21 .35 .91"/><camera name="side" pos="0.6 -3.4 0.9" xyaxes="1 0 0 0 0 1"/><camera name="front" pos="4.2 0 1.0" xyaxes="0 1 0 0 -.25 .97"/>
      {''.join(terrain)}
      <body name="torso" pos="-.25 0 {body_z:.4f}"><camera name="tracking" pos="-1.1 -2.0 1.1" xyaxes=".86 -.51 0 .21 .35 .91"/><freejoint name="torso_free"/>{chassis_geoms}{arm_mounts}{counterweight}{''.join(legs)}</body>
      </worldbody><actuator>{''.join(actuators)}</actuator>
    </mujoco>'''
    if mass_scale != 1.:
        xml = re.sub(r'mass="([0-9.]+)"', lambda m: f'mass="{float(m.group(1))*mass_scale:.4g}"', xml)
        # A proportionally lighter build also carries smaller actuators, so the
        # transmission's viscous damping and reflected inertia scale with it.
        xml = re.sub(r'damping="([0-9.]+)"', lambda m: f'damping="{float(m.group(1))*mass_scale:.4g}"', xml)
        xml = re.sub(r'armature="([0-9.]+)"', lambda m: f'armature="{float(m.group(1))*mass_scale:.4g}"', xml)
    return xml


class StairEnv:
    def __init__(self, tread: float, rise: float, steps: int, seconds: float, render: bool = False, record_path: str | None = None, landing: float = 0., efforts: tuple = (6, 15, 15), travel: tuple = (.9, .8), low_reach_cap: float = .40, torque_weight: float = 1., mass_scale: float = 1., pitch_limit: float = .72, open_risers: bool = False, foot_friction: float = 1.1, servo_kp: float = 30., hook_feet: bool = False, upper_length: float = .175, lower_length: float = LOWER, summit_gait: bool = False, contact_gait: bool = False, rear_home_scale: float = .7, slope_home: bool = False, horizontal_scale: float = 1., step_levels: int = 1, simultaneous_levels: bool = False, foot_forward: float = 0., leg_count: int = 6, tread_gap: float = 0., counterweight_mass: float = 0., counterweight_x: float = 0., upper_leg_z: float = .08, upper_leg_x: float = .118, arm_upper_length: float = .22, arm_lower_length: float = .42, level_gate: bool = True, arm_gait: bool = False, pitch_servo: bool = False, progress_weight: float = 1., tail_step_levels: int = 0, hand_paddle: bool = False, video_fps: float = 30., ankle_feet: bool = False,
        video_width: int = 640, video_height: int = 720, video_views: int = 2,
        penetration_penalty: float = 0., link_penetration_penalty: float | None = None,
        stuck_penalty: float = 0., pace_penalty: float = 0., launch_penalty: float = 0., contort_penalty: float = 0., air_penalty: float = 0., foot_shape: str = 'sphere', start_x: float = START_X, roll_penalty: float = 0., pitch_penalty: float = 0.,
        quad_arms: bool = False, foothold_plan: bool = False,
        arm_swing: bool = False, anti_tip: bool = False,
        touchdown_gate: bool = False, real_quad: bool = False):
        self.foot_shape = foot_shape if foot_shape in ('sphere', 'flat', 'point') else 'sphere'
        self.ankle_feet = bool(ankle_feet)
        self.start_x = float(start_x)
        if self.ankle_feet:
            leg_count = 6
        if leg_count not in (4, 6, 8):
            raise ValueError('leg_count must be 4, 6 or 8')
        self.joints_per_leg = 4 if self.ankle_feet else 3
        self.ankle_bias = 0.
        self.ankle_pitch_gain = 1.
        self.leg_count = leg_count
        self.quad_arms = bool(quad_arms) and leg_count == 6 and not self.ankle_feet
        self.foothold_plan = bool(foothold_plan)
        self.arm_indices = ((6, 7) if leg_count == 8 else (4, 5)) if (leg_count == 8 or self.quad_arms) else ()
        self.arm_swing = bool(arm_swing) and self.quad_arms
        self.anti_tip = bool(anti_tip)
        self.touchdown_gate = bool(touchdown_gate)
        self.upper_leg_z, self.upper_leg_x = float(upper_leg_z), float(upper_leg_x)
        self.arm_upper_length, self.arm_lower_length = float(arm_upper_length), float(arm_lower_length)
        self.hand_pose = (-.55, .45)
        self.real_quad = bool(real_quad)
        if self.real_quad:
            leg_count = self.leg_count = 4
            self.joints_per_leg = 3
        self.leg_config = (REAL_QUAD if self.real_quad else
                           leg_layout(leg_count, upper_leg_z, upper_leg_x,
                                      arm_upper_length, arm_lower_length,
                                      quad_arms=self.quad_arms))
        if counterweight_mass < 0 or not -.22 <= counterweight_x <= .22:
            raise ValueError('counterweight mass must be nonnegative and x must be within +/-0.14 m')
        self.counterweight_mass = float(counterweight_mass)
        self.counterweight_target = float(counterweight_x)
        self.model = mujoco.MjModel.from_xml_string(xml_model(tread, rise, steps, landing, efforts, travel, mass_scale, open_risers, foot_friction, servo_kp, hook_feet, upper_length, lower_length, summit_gait, horizontal_scale=horizontal_scale, foot_forward=foot_forward, legs_config=self.leg_config, tread_gap=tread_gap, counterweight_mass=counterweight_mass, pitch_servo=pitch_servo, hand_paddle=hand_paddle, ankle_feet=self.ankle_feet, foot_shape=self.foot_shape, anti_tip=self.anti_tip, real_quad=self.real_quad,
                               body_z=(.21 if self.real_quad else BODY_Z)))
        self.initial_body_z = (.21 if self.real_quad else BODY_Z) - (lower_length-LOWER)*LOWER_VERTICAL/LOWER
        self.upper_length, self.lower_length = upper_length, lower_length
        self.horizontal_scale = horizontal_scale
        self.step_levels = max(1, int(step_levels))
        self.base_step_levels = self.step_levels
        self.tail_step_levels = max(1, int(tail_step_levels)) if tail_step_levels else self.step_levels
        self.level_gate = bool(level_gate)
        self.arm_gait = bool(arm_gait) and leg_count == 8
        self.simultaneous_levels = bool(simultaneous_levels)
        self.foot_forward = float(foot_forward)
        self.video_fps = float(video_fps)
        self.video_width = int(video_width)
        self.video_height = int(video_height)
        self.video_views = min(int(video_views), 4)
        self.penetration_penalty = float(penetration_penalty)
        self.link_penetration_penalty = (float(penetration_penalty) if link_penetration_penalty is None
                                       else float(link_penetration_penalty))
        self.stuck_penalty = float(stuck_penalty)
        self.pace_penalty = float(pace_penalty)
        self.launch_penalty = float(launch_penalty)
        self.contort_penalty = float(contort_penalty)
        self.air_penalty = float(air_penalty)
        self.roll_penalty = float(roll_penalty)
        self.pitch_penalty = float(pitch_penalty)
        self.legs = tuple((x*horizontal_scale, y, yaw, side, .005+z_offset,
                           arm_upper if arm_upper is not None else upper_length,
                           arm_lower if arm_lower is not None else lower_length)
                          for x, y, yaw, side, z_offset, arm_upper, arm_lower in self.leg_config)
        self.gait_legs = self.legs[:4] if self.quad_arms else (self.legs if self.arm_gait else self.legs[:6])
        self.slope_home = slope_home
        self.contact_gait, self.rear_home_scale = contact_gait, rear_home_scale
        self.configured_contact_gait = contact_gait
        self.summit_gait = summit_gait
        self.initial_joint_ranges = self.model.jnt_range.copy()
        self.initial_control_ranges = self.model.actuator_ctrlrange.copy()
        self.hook_feet = bool(hook_feet)
        # Clawed feet stand on the toe tips, so the swing target rides 8 mm
        # higher and placement may hang the toe slightly over a slab edge.
        if self.hook_feet:
            self.foot_clearance = .040
            self.edge_margin = .012
        if self.real_quad:
            # The flat plate is the contact plane: 6 mm half-thickness plus
            # a millimetre of press, not the toe-tip hover clearance.
            self.foot_clearance = .007
        # Feet aim foot_press below the geometric touch point: exact-touch
        # targets leave zero contact margin, so stance legs read as air
        # steps. A millimetre of press keeps contacts registered. Chains
        # must be trained AND replayed under the same press to stay
        # self-consistent. HEXAPOD_FOOT_PRESS overrides for A/B tests.
        self.foot_press = float(os.environ.get('HEXAPOD_FOOT_PRESS', '.001'))
        self.pitch_limit = float(pitch_limit)
        self.travel = tuple(travel)
        self.configured_travel = tuple(travel)
        self.low_reach_cap = float(low_reach_cap)
        if self.real_quad:
            # The .40 cap was tuned for the tall model's metre-long legs; for
            # the real quad it leaves stance targets at the edge of the leg
            # workspace (knees near full extension -> zero stability margin).
            # Cap body height adaptively at 68% of actual leg extension.
            self.low_reach_cap = .68*(self.upper_length*self.horizontal_scale
                                      + self.lower_length)
        self.configured_low_reach_cap = self.low_reach_cap
        self.torque_weight = float(torque_weight)
        self.progress_weight = float(progress_weight)
        self.mass_scale = float(mass_scale)
        self.data = mujoco.MjData(self.model)
        self.seconds, self.render = seconds, render
        self.tread, self.tread_gap, self.step_spacing, self.rise, self.steps = tread, tread_gap, tread+tread_gap, rise, steps
        self.landing = landing
        self.open_risers = bool(open_risers)
        self.foot_friction = float(foot_friction)
        self.servo_kp = float(servo_kp)
        self.step_ids = {self.model.geom(f'step{i}').id: i+1 for i in range(steps)}
        self.surface_ids = set(self.step_ids) | {self.model.geom('ground').id}
        # Three 300 mm risers reach 0.9 m: the legacy absolute 0.75 m
        # ceiling incorrectly treated a valid high position as a fall.
        self.height_ceiling = steps * rise + .75
        self.viewer = None
        if record_path:
            from video_sink import place_video
            record_path = place_video(record_path)
        self.record_path = record_path
        self.renderer = None
        self.tracking_renderer = None
        self.side_renderer = None
        self.front_renderer = None
        self.nstep = max(1, round(seconds / self.model.opt.timestep))
        leg_joint_names = ("yaw", "hip", "knee") + (("ankle",) if self.ankle_feet else ())
        self.qpos = [self.model.joint(f"leg{i}_{j}_j").qposadr[0] for i in range(leg_count) for j in leg_joint_names]
        self.qvel = [self.model.joint(f"leg{i}_{j}_j").dofadr[0] for i in range(leg_count) for j in leg_joint_names]
        self.counterweight_qpos = (self.model.joint('counterweight_slide').qposadr[0]
                                   if counterweight_mass > 0 else None)
        self.counterweight_actuator = (self.model.actuator('counterweight_servo').id
                                       if counterweight_mass > 0 else None)
        self.chassis_pitch_actuator = (self.model.actuator('chassis_pitch_servo').id
                                       if pitch_servo else None)
        self.chassis_pitch_qpos = (self.model.joint('chassis_pitch_j').qposadr[0]
                                   if pitch_servo else None)
        self.chassis_pitch_dof = (self.model.joint('chassis_pitch_j').dofadr[0]
                                  if pitch_servo else None)
        _arm_set = set(self.arm_indices)
        self.foot_ids = np.array([self.model.geom(f"foot{i}").id
                                  for i in range(leg_count) if i not in _arm_set])
        self.hand_ids = np.array([self.model.geom(f"hand{i}").id for i in self.arm_indices])
        self.all_contact_ids = np.concatenate((self.foot_ids, self.hand_ids))
        self.gait_feet_ids = (self.foot_ids[:4] if self.quad_arms
                               else self.all_contact_ids if self.arm_gait else self.foot_ids)
        # Contact-plane offset: vertical half-extent for boxes/ellipsoids,
        # radius for spheres and capsules (their size[2] is 0). Using
        # size[0] on the flat foot box charged 21 mm of phantom penetration
        # for every correct plant.
        self.contact_radii = np.array([float(self.model.geom_size[g][2] or self.model.geom_size[g][0])
                                       for g in self.gait_feet_ids])
        # Link-penetration probe: every non-end-effector geom (leg/arm links,
        # chassis, joint covers) is sampled as center + capsule endpoints and
        # checked against stair slab AABBs. End-effectors are covered by the
        # dedicated contact-radius metric above.
        _skip_prefix = ('step', 'ground', 'foot', 'hand', 'toe', 'pad', 'cam')
        link_ids, link_rads, link_hls = [], [], []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ''
            if gname.startswith(_skip_prefix):
                continue
            gtype = int(self.model.geom_type[gid])
            gsize = self.model.geom_size[gid]
            if gtype == 3:      # capsule: radius + half-length along local z
                link_ids.append(gid); link_rads.append(float(gsize[0])); link_hls.append(float(gsize[1]))
            elif gtype == 2:    # sphere
                link_ids.append(gid); link_rads.append(float(gsize[0])); link_hls.append(0.)
            elif gtype == 4:    # ellipsoid
                link_ids.append(gid); link_rads.append(float(np.max(gsize[:3]))); link_hls.append(0.)
            elif gtype == 6:    # box: half-diagonal bound
                link_ids.append(gid); link_rads.append(float(np.linalg.norm(gsize[:3]))); link_hls.append(0.)
            elif gtype == 5:    # cylinder
                link_ids.append(gid); link_rads.append(float(np.hypot(gsize[0], gsize[1]))); link_hls.append(0.)
            else:
                continue
            # Skip oversized geoms (chassis shell, counterweight rail): a
            # bounding-sphere approx on a ~20cm body panel would report
            # constant false penetration while climbing.
            if link_rads[-1] > .08:
                link_ids.pop(); link_rads.pop(); link_hls.pop()
        self._link_ids = np.array(link_ids, dtype=int)
        self._link_rads = np.array(link_rads)
        self._link_hls = np.array(link_hls)
        self._geom_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
                            for g in range(self.model.ngeom)]
        # Hook toes share the leg's support accounting; one leg stays one support.
        self.leg_of_geom = {int(g): i for i, g in enumerate(self.foot_ids)}
        self.support_ids = set(int(g) for g in self.foot_ids)
        for i, geom_id in zip(self.arm_indices, self.hand_ids):
            self.leg_of_geom[int(geom_id)] = i
            self.support_ids.add(int(geom_id))
        if self.hook_feet:
            for i in range(len(self.foot_ids)):
                toe = int(self.model.geom(f"toe{i}").id)
                self.leg_of_geom[toe] = i
                self.support_ids.add(toe)
        if self.foot_forward > 0:
            for i in range(len(self.foot_ids)):
                pad = int(self.model.geom(f"foot_pad{i}").id)
                self.leg_of_geom[pad] = i
                self.support_ids.add(pad)
        # Only walking limbs earn per-level support credit; arm outriggers
        # stabilize but cannot shoulder a stair level on their own.
        self.leg_credit_ids = frozenset(range(4 if self.quad_arms else min(leg_count, 6)))
        self.credit_foot_ids = self.foot_ids[:len(self.leg_credit_ids)]
        self.base = self.model.joint("torso_free").qposadr[0]
        self.upper_leg_body_ids = ([self.model.body(f'leg{i}_yaw').id for i in (6, 7)]
                                   if leg_count == 8 else
                                   [self.model.body(f'leg{i}_yaw').id for i in (4, 5)]
                                   if self.quad_arms else [])
        if render:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.model, self.data)
        if record_path:
            self.renderer = mujoco.Renderer(self.model, height=self.video_height, width=self.video_width)
            self.tracking_renderer = (mujoco.Renderer(self.model, height=self.video_height, width=self.video_width)
                                      if self.video_views > 1 else None)
            self.side_renderer = (mujoco.Renderer(self.model, height=self.video_height, width=self.video_width)
                                  if self.video_views > 2 else None)
            self.front_renderer = (mujoco.Renderer(self.model, height=self.video_height, width=self.video_width)
                                   if self.video_views > 3 else None)

    def set_morphology(self, upper_leg_z=None, upper_leg_x=None, counterweight_x=None,
                       arm_upper_length=None, arm_lower_length=None, hand_pose=None,
                       ankle_bias=None, ankle_pitch_gain=None, refresh_const=True,
                       leg_upper_length=None, leg_lower_length=None, mount_dy=None,
                       foot_length=None):
        if self.real_quad and (leg_upper_length is not None or
                               leg_lower_length is not None or mount_dy is not None
                               or foot_length is not None):
            old_upper, old_lower = self.upper_length, self.lower_length
            self.upper_length = (self.upper_length if leg_upper_length is None
                                 else float(leg_upper_length))
            self.lower_length = (self.lower_length if leg_lower_length is None
                                 else float(leg_lower_length))
            if not .06 <= self.upper_length <= .14 or not .16 <= self.lower_length <= .34:
                raise ValueError('leg lengths are outside the supported model range')
            hs = self.horizontal_scale
            for leg_index, (x, y, yaw, side, z_offset, _, _) in enumerate(self.leg_config):
                yaw_body = self.model.body(f'leg{leg_index}_yaw').id
                if mount_dy is not None:
                    self.model.body_pos[yaw_body, 1] = y + mount_dy*side
                upper_body = self.model.body(f'leg{leg_index}_upper').id
                lower_body = self.model.body(f'leg{leg_index}_lower').id
                self.model.body_pos[lower_body, 0] = self.upper_length*hs
                up, uq, us = _capsule_frame(
                    (0., 0., 0.), (self.upper_length*hs, 0., .041), .022)
                lp, lq, ls_ = _capsule_frame(
                    (0., 0., 0.),
                    (.36*self.lower_length*hs, 0., -.93*self.lower_length), .018)
                for geom_id in range(self.model.ngeom):
                    body = self.model.geom_bodyid[geom_id]
                    if self.model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                        continue
                    if body == upper_body:
                        self.model.geom_pos[geom_id] = up
                        self.model.geom_quat[geom_id] = uq
                        self.model.geom_size[geom_id, 1] = us[1]
                    elif body == lower_body:
                        self.model.geom_pos[geom_id] = lp
                        self.model.geom_quat[geom_id] = lq
                        self.model.geom_size[geom_id, 1] = ls_[1]
                # Geom masses compile into body_mass; scale the link mass
                # with link length (capsule mass ~ proportional to length).
                self.model.body_mass[upper_body] += .10*(self.upper_length-old_upper)/.11
                self.model.body_mass[lower_body] += .13*(self.lower_length-old_lower)/.22
                foot = self.model.geom(f'foot{leg_index}').id
                if foot_length is not None:
                    fl = float(np.clip(foot_length, .02, .12))
                    prev_fl = getattr(self, '_foot_half', .027)
                    self.model.geom_size[foot, 0] = fl
                    # Width tracks length but stays narrow enough that
                    # neighbouring feet never collide.
                    self.model.geom_size[foot, 1] = min(.04, .021*fl/.027)
                    self.model.geom_pos[foot] = (.36*self.lower_length*hs + (fl-.027),
                                                 0., -.93*self.lower_length-.006)
                    self.model.body_mass[lower_body] += .02*(fl-prev_fl)/.027
                    # Keep the claw lip at the plate's leading edge: with a
                    # long plate it would otherwise poke ~2 cm past the sole
                    # and catch risers during the swing.
                    toe_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                               f'toe{leg_index}')
                    if toe_id >= 0:
                        self.model.geom_pos[toe_id] = (self.model.geom_pos[foot, 0]+fl-.012,
                                                       0., self.model.geom_pos[foot, 2]+.006)
                    self._foot_half = fl
                else:
                    self.model.geom_pos[foot] = (.36*self.lower_length*hs, 0.,
                                                 -.93*self.lower_length-.006)
            dy = 0. if mount_dy is None else mount_dy
            self.legs = tuple((x*hs, y + dy*side, yaw, side, .005+z_offset,
                               self.upper_length, self.lower_length)
                              for x, y, yaw, side, z_offset, _, _ in self.leg_config)
            self.gait_legs = self.legs
            # Spawn/stance height tracks shank length (shank is ~93% vertical).
            self.initial_body_z = .21 + (self.lower_length-.22)*.93
            # The reach cap follows leg length: 68% of extension keeps the
            # stance target inside the stable workspace.
            self.low_reach_cap = .68*(self.upper_length*self.horizontal_scale
                                      + self.lower_length)
            if refresh_const:
                mujoco.mj_setConst(self.model, self.data)
        if ankle_bias is not None:
            self.ankle_bias = float(np.clip(ankle_bias, -.6, .6))
        if ankle_pitch_gain is not None:
            self.ankle_pitch_gain = float(np.clip(ankle_pitch_gain, 0., 2.5))
        if hand_pose is not None:
            hip, knee = map(float, hand_pose)
            if not (-.9 <= hip <= .9 and -.8 <= knee <= .8):
                raise ValueError('hand pose exceeds joint limits')
            self.hand_pose = (hip, knee)
        if (upper_leg_z is not None or upper_leg_x is not None or
                arm_upper_length is not None or arm_lower_length is not None):
            self.upper_leg_z = self.upper_leg_z if upper_leg_z is None else float(upper_leg_z)
            self.upper_leg_x = self.upper_leg_x if upper_leg_x is None else float(upper_leg_x)
            self.arm_upper_length = self.arm_upper_length if arm_upper_length is None else float(arm_upper_length)
            self.arm_lower_length = self.arm_lower_length if arm_lower_length is None else float(arm_lower_length)
            if not .1 <= self.arm_upper_length <= .55 or not .15 <= self.arm_lower_length <= .8:
                raise ValueError('arm lengths are outside the supported model range')
            if self.leg_count == 8 or self.quad_arms:
                self.leg_config = leg_layout(self.leg_count, self.upper_leg_z, self.upper_leg_x,
                                             self.arm_upper_length, self.arm_lower_length,
                                             quad_arms=self.quad_arms)
                self.legs = tuple((x*self.horizontal_scale, y, yaw, side, .005+z_offset,
                                   arm_upper if arm_upper is not None else self.upper_length,
                                   arm_lower if arm_lower is not None else self.lower_length)
                                  for x, y, yaw, side, z_offset, arm_upper, arm_lower in self.leg_config)
                self.gait_legs = self.legs[:4] if self.quad_arms else (self.legs if self.arm_gait else self.legs[:6])
                for leg_index, body_id in zip(((6, 7) if self.leg_count == 8 else (4, 5)), self.upper_leg_body_ids):
                    x, y, yaw, _, z_offset, _, _ = self.leg_config[leg_index]
                    self.model.body_pos[body_id] = [x*self.horizontal_scale, y, -.051+z_offset]
                    self.model.body_quat[body_id] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
                    upper_body = self.model.body(f'leg{leg_index}_upper').id
                    lower_body = self.model.body(f'leg{leg_index}_lower').id
                    self.model.body_pos[upper_body, 0] = self.arm_upper_length*self.horizontal_scale
                    self.model.body_pos[lower_body, 0] = self.arm_upper_length*self.horizontal_scale
                    hs = self.horizontal_scale
                    for geom_id in range(self.model.ngeom):
                        if (self.model.geom_bodyid[geom_id] == upper_body and
                                self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_CAPSULE):
                            self.model.geom_size[geom_id, 1] = math.hypot(self.arm_upper_length*self.horizontal_scale, .041)/2
                            break
                    vis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                              f'arm_vis_upper{leg_index}')
                    if vis_id >= 0:
                        vp, vq, vs = _capsule_frame((0., 0., 0.),
                                                    (self.arm_upper_length*hs, 0., .041), .022)
                        self.model.geom_pos[vis_id] = vp
                        self.model.geom_quat[vis_id] = vq
                        self.model.geom_size[vis_id] = vs
                    lower_length_scale = self.arm_lower_length/LOWER
                    hand = self.model.geom(f'{"hand" if leg_index in self.arm_indices else "foot"}{leg_index}').id
                    self.model.geom_pos[hand, 0] = LOWER_HORIZONTAL*lower_length_scale*hs
                    self.model.geom_pos[hand, 2] = LOWER_VERTICAL*lower_length_scale
                    for geom_id in range(self.model.ngeom):
                        if (self.model.geom_bodyid[geom_id] == lower_body and
                                self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_CAPSULE):
                            self.model.geom_size[geom_id, 1] = self.arm_lower_length/2
                            break
                    vis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                              f'arm_vis_lower{leg_index}')
                    if vis_id >= 0:
                        vp, vq, vs = _capsule_frame(
                            (0., 0., 0.),
                            (LOWER_HORIZONTAL*lower_length_scale*hs, 0., LOWER_VERTICAL*lower_length_scale), .018)
                        self.model.geom_pos[vis_id] = vp
                        self.model.geom_quat[vis_id] = vq
                        self.model.geom_size[vis_id] = vs
                    strut_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                                 f'arm_strut{leg_index}')
                    if strut_id >= 0:
                        sp, sq, ss = _capsule_frame(
                            (.015, 0., .025),
                            (self.arm_upper_length*hs-.015, 0., .050), .02)
                        self.model.geom_pos[strut_id] = sp
                        self.model.geom_quat[strut_id] = sq
                        self.model.geom_size[strut_id] = ss
                if refresh_const:
                    # mj_setConst mid-rollout corrupts solver/contact state;
                    # callers switching morphology during a rollout must skip it.
                    mujoco.mj_setConst(self.model, self.data)
        if counterweight_x is not None:
            if not -.22 <= counterweight_x <= .22:
                raise ValueError('counterweight x must be within +/-0.14 m')
            self.counterweight_target = float(counterweight_x)

    def rollout(self, params: np.ndarray, terrain=False, warm=None, handoff=None, trace=None) -> tuple[float, dict]:
        if terrain and len(TERRAIN_NAMES) < len(params) < len(STAGE_NAMES):
            params = np.concatenate((params, STAGE_DEFAULT[len(params)-len(TERRAIN_NAMES):]))
        expected = (len(STAGE_NAMES) if len(params) == len(STAGE_NAMES) else len(TERRAIN_NAMES)) if terrain else 11
        if params.shape != (expected,) or not np.isfinite(params).all():
            raise ValueError(f'Expected {expected} finite gait parameters')
        warm_segments = []
        if terrain and warm is not None:
            entries = warm if isinstance(warm, list) else [warm]
            for entry in entries:
                warm_params = np.asarray(entry[0], dtype=float)
                if warm_params.shape != params.shape:
                    raise ValueError('warm and candidate policies must have the same parameter count')
                warm_segments.append((warm_params, float(entry[1]),
                                      int(entry[2]) if len(entry) > 2 and entry[2] else None))
            warm_segments.sort(key=lambda seg: seg[1])
        self.model.jnt_range[:] = self.initial_joint_ranges
        self.model.actuator_ctrlrange[:] = self.initial_control_ranges
        self.contact_gait = self.configured_contact_gait
        self.travel = self.configured_travel
        self.low_reach_cap = self.configured_low_reach_cap
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.base:self.base+3] = [self.start_x, 0, self.initial_body_z]
        self.data.qpos[self.base+3:self.base+7] = [1, 0, 0, 0]
        if not terrain:
            phases = params[:6]
            hip_amp, knee_amp, yaw_amp, freq, lift = params[6:]
        # Reflected initial joint angles match the symmetric CAD pose.
        self.data.qpos[self.qpos] = 0
        self.data.ctrl[:] = 0
        if self.quad_arms:
            # Arms spawn in their fixed outrigger pose; the all-zero joint
            # pose would bury the hands under the floor during settle.
            for i in self.arm_indices:
                self.data.qpos[self.qpos[3*i:3*i+3]] = [0., *self.hand_pose]
                self.data.ctrl[3*i:3*i+3] = [0., *self.hand_pose]
        if self.counterweight_actuator is not None:
            self.data.ctrl[self.counterweight_actuator] = self.counterweight_target
        mujoco.mj_forward(self.model, self.data)
        settle_steps = round(.5 / self.model.opt.timestep)
        for _ in range(settle_steps):
            mujoco.mj_step(self.model, self.data)
        start_x = float(self.data.qpos[self.base])
        chain = [warm_p for warm_p, _, _ in warm_segments] + [params]
        chain_levels = [seg[2] or self.base_step_levels for seg in warm_segments] + [self.tail_step_levels]
        active = 0
        gait = ((StagedTerrainGait if len(chain[0]) == len(STAGE_NAMES) else TerrainGait)(self, chain[0], self.gait_legs)
                if terrain else None)
        self.step_levels = chain_levels[active]
        if terrain and (self.leg_count == 8 or self.quad_arms) and not self.arm_gait:
            # Keep the two hands extended while the feet execute the crawl.
            for i in self.arm_indices:
                self.data.ctrl[3*i:3*i+3] = [0., *self.hand_pose]
        writer = None
        frame_period = max(1, round(1 / (self.video_fps * self.model.opt.timestep)))
        overlay_font = None
        if self.record_path:
            import imageio_ffmpeg
            from PIL import ImageFont
            font_path = Path("C:/Windows/Fonts/msyh.ttc")
            overlay_font = ImageFont.truetype(str(font_path), 20) if font_path.exists() else ImageFont.load_default()
            self.video_cols = 2 if self.video_views > 2 else self.video_views
            self.video_rows = (self.video_views + self.video_cols - 1) // self.video_cols
            writer = imageio_ffmpeg.write_frames(self.record_path,
                                                (self.video_width * self.video_cols, self.video_height * self.video_rows),
                                                fps=int(round(self.video_fps)), codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", output_params=["-crf", "18", "-movflags", "+faststart"])
            writer.send(None)
        fall_event = False
        max_supported_step = 0
        # Per-leg accumulated loaded-contact time on each step level. A level
        # only earns climb credit after a foot has shouldered it for >=1 s;
        # momentary touches during a topple do not count.
        leg_level_time = np.zeros((6, self.steps+1))
        max_feet_on_steps = 0
        max_foot_contacts = 0
        max_hand_contacts = 0
        max_foot_proximity = 0.
        max_hand_proximity = 0.
        max_penetration = 0.
        max_link_penetration = 0.
        # Penetration observed while the candidate tail expert controls (all
        # warm thresholds passed). Warm replays are frozen trajectories shared
        # by every candidate, so penalizing their penetration gives CEM no
        # selection gradient — only tail-controlled penetration is trainable.
        max_penetration_tail = 0.
        max_link_penetration_tail = 0.
        stuck_seconds = 0.
        contort_seconds = 0.
        roll_seconds = 0.
        pitch_seconds = 0.
        air_seconds = 0.
        stuck_window = max(1, round(1. / self.model.opt.timestep))
        stuck_ref_x = None
        stuck_ref_k = 0
        pace_crossings = []
        pace_next_z = None
        pace_max_z = -1e9
        pace_excess = 0.
        launch_excess = 0.
        slab_thick = min(.02, self.rise) if self.open_risers else None
        link_slabs = None
        if terrain and len(self._link_ids):
            _si = np.arange(self.steps)
            _xa = _si * self.step_spacing
            _xb = _xa + self.tread
            _xb[-1] += self.landing
            _zt = (_si + 1) * self.rise
            _zb = _zt - (slab_thick if slab_thick else _zt)
            link_slabs = np.stack((_xa, _xb, _zb, _zt), axis=1)
        success_hold = 0.
        max_success_hold = 0.
        supported = {}
        max_support_potential = 0.
        max_lateral = 0.
        max_base_x = start_x
        max_gated_x = start_x
        peak_air_seconds = 0.
        peak_stuck_seconds = 0.
        force_sum = np.zeros(len(self.qpos))
        force_peak = np.zeros(len(self.qpos))
        force_steps = 0
        for k in range(self.nstep):
            t = k * self.model.opt.timestep
            if terrain:
                if warm_segments and active < len(warm_segments) and self.data.qpos[self.base] > warm_segments[active][1]:
                    active += 1
                    if handoff is not None:
                        handoff(active)
                    next_params = chain[active]
                    prev_params = chain[active-1]
                    fresh = (StagedTerrainGait if len(next_params) == len(STAGE_NAMES) else TerrainGait)(self, next_params, self.gait_legs)
                    for attr in ('reference_x', 'reference_y', 'reference_z', 'pitch',
                                 'slot', 'start', 'target', 'placed_levels', 'active', 'parked', 'feet',
                                 'virtual_time', 'physical_time', 'phase_wait', 'initial_home', 'last_t'):
                        if hasattr(gait, attr):
                            setattr(fresh, attr, getattr(gait, attr))
                    # home must stay the nominal stance offset from spawn; the
                    # fresh gait would otherwise adopt mid-climb foot offsets.
                    fresh.home = gait.home.copy()
                    if prev_params[4]:
                        fresh.home[:, 1] *= next_params[4]/prev_params[4]
                    # The warm gait mutates env.travel/low_reach_cap/contact_gait
                    # every control step; a fresh staged gait must re-capture the
                    # configured values or it inherits the warm blend offsets.
                    if hasattr(fresh, 'initial_reach_cap'):
                        fresh.initial_reach_cap = self.configured_low_reach_cap
                        fresh.maximum_travel = self.configured_travel
                        fresh.stage_contact = self.configured_contact_gait
                    fresh.last_t = gait.last_t
                    gait = fresh
                    self.step_levels = chain_levels[active]
                if k % 5 == 0:
                    commands = gait.control(t)
                    self.data.ctrl[:len(commands)] = commands
                    if (self.leg_count == 8 or self.quad_arms) and not self.arm_gait and not (self.arm_swing and len(commands) >= 3*self.arm_indices[-1]+3):
                        for i in self.arm_indices:
                            self.data.ctrl[3*i:3*i+3] = [0., *self.hand_pose]
                    if self.counterweight_actuator is not None:
                        self.data.ctrl[self.counterweight_actuator] = self.counterweight_target
                    if self.chassis_pitch_actuator is not None:
                        rot = np.empty(9)
                        mujoco.mju_quat2Mat(rot, self.data.qpos[3:7])
                        torso_pitch = math.asin(float(np.clip(-rot[6], -1., 1.)))
                        target = float(np.clip(1.2*torso_pitch, -.55, .55))
                        self.data.ctrl[self.chassis_pitch_actuator] = float(np.clip(
                            60.*(target-self.data.qpos[self.chassis_pitch_qpos])
                            -10.*self.data.qvel[self.chassis_pitch_dof], -.55, .55))
            else:
                ramp = min(1.0, t / .8)
                for i, (_, _, _, side, _, _, _) in enumerate(self.leg_config[:6]):
                    phase = 2 * math.pi * freq * t + phases[i]
                    swing = math.sin(phase)
                    stance = max(0, math.cos(phase))
                    self.data.ctrl[3*i] = np.clip(ramp * yaw_amp * swing * side, -.9, .9)
                    self.data.ctrl[3*i+1] = ramp * hip_amp * swing
                    self.data.ctrl[3*i+2] = ramp * (knee_amp * max(0, swing) + lift * stance)
            mujoco.mj_step(self.model, self.data)
            force = np.abs(self.data.actuator_force[:len(self.qpos)])
            force_sum += force
            force_peak = np.maximum(force_peak, force)
            force_steps += 1
            if k % 10 == 0:
                supported = self.top_supports()
                foot_levels = [v for i, v in supported.items() if i in self.leg_credit_ids]
                hand_levels = [v for i, v in supported.items() if i not in self.leg_credit_ids]
                max_foot_contacts = max(max_foot_contacts, len(foot_levels))
                max_hand_contacts = max(max_hand_contacts, len(hand_levels))
                if active == len(warm_segments):
                    # Air-step metric: a stance leg with no contact on any
                    # step/ground surface is stepping on air. Tail-expert
                    # region only — warm replays share the same constant
                    # offset problem as stuck/contort metrics.
                    contacted = set()
                    for contact in self.data.contact:
                        a, b = int(contact.geom1), int(contact.geom2)
                        if a in self.support_ids and b in self.surface_ids:
                            contacted.add(self.leg_of_geom[a])
                        elif b in self.support_ids and a in self.surface_ids:
                            contacted.add(self.leg_of_geom[b])
                    # Open-riser void check: tread boxes float, so the floor
                    # under them is reachable. A stance foot contacting the
                    # ground far below the tread above its x is air-stepping
                    # inside the staircase, not a real support.
                    def _tread_top(x):
                        if x < 0:
                            return 0.
                        idx = int(x/self.step_spacing)
                        if idx >= self.steps:
                            return self.steps*self.rise
                        local = x-idx*self.step_spacing
                        bl = self.tread+(self.landing if idx == self.steps-1 else 0.)
                        return (idx+1)*self.rise if local < bl else 0.
                    legit = set()
                    for leg_i in contacted:
                        if leg_i >= len(self.foot_ids) or leg_i >= len(self.contact_radii):
                            legit.add(leg_i)
                            continue
                        geom_id = int(self.foot_ids[leg_i])
                        bottom = float(self.data.geom_xpos[geom_id][2]) - float(self.contact_radii[leg_i])
                        if _tread_top(float(self.data.geom_xpos[geom_id][0])) <= bottom + .12:
                            legit.add(leg_i)
                    contacted = legit
                    swing = getattr(gait, 'active', None)
                    swing_leg = (self.leg_of_geom.get(int(self.gait_feet_ids[swing]))
                                 if swing is not None else None)
                    stance = [i for i in range(self.leg_count) if i != swing_leg]
                    if getattr(gait, 'arm_swing_now', False):
                        stance = [i for i in stance if i not in self.arm_indices]
                    air = sum(1 for i in stance if i not in contacted)
                    air_seconds += air / max(1, len(stance)) * 10 * self.model.opt.timestep
                max_feet_on_steps = max(max_feet_on_steps, len(foot_levels))
                foot_positions = self.data.geom_xpos[self.foot_ids]
                proximity = []
                for fx, fy, fz in foot_positions:
                    nearest = math.inf
                    for step in range(self.steps):
                        left = step*self.step_spacing
                        right = left+self.tread
                        dx = left-fx if fx < left else fx-right if fx > right else 0.
                        dz = fz-((step+1)*self.rise+getattr(self, 'foot_clearance', .032))
                        nearest = min(nearest, math.hypot(dx, dz))
                    proximity.append(max(0., 1.-nearest/.45))
                max_foot_proximity = max(max_foot_proximity, float(np.mean(proximity)))
                if len(self.hand_ids):
                    hprox = []
                    for hx, hy, hz in self.data.geom_xpos[self.hand_ids]:
                        nearest = math.inf
                        for step in range(self.steps):
                            left = step*self.step_spacing
                            right = left+self.tread
                            dx = left-hx if hx < left else hx-right if hx > right else 0.
                            dz = hz-((step+1)*self.rise+.038)
                            nearest = min(nearest, math.hypot(dx, dz))
                        hprox.append(max(0., 1.-nearest/.45))
                    max_hand_proximity = max(max_hand_proximity, float(np.mean(hprox)))
                tips = self.data.geom_xpos[self.gait_feet_ids]
                for pos, rad in zip(tips, self.contact_radii):
                    for si in range(self.steps):
                        xa = si*self.step_spacing
                        xb = xa+self.tread+(self.landing if si == self.steps-1 else 0.)
                        zt = (si+1)*self.rise
                        zb = zt-(slab_thick if slab_thick else zt)
                        gx = xa-pos[0] if pos[0] < xa else pos[0]-xb if pos[0] > xb else 0.
                        gy = abs(pos[1])-1.2
                        gy = gy if gy > 0 else 0.
                        gz = zb-pos[2] if pos[2] < zb else pos[2]-zt if pos[2] > zt else 0.
                        pen = rad-math.sqrt(gx*gx+gy*gy+gz*gz)
                        if pen > max_penetration:
                            max_penetration = pen
                        if active == len(warm_segments) and pen > max_penetration_tail:
                            max_penetration_tail = pen
                levels = foot_levels
                # Keep climb-level progress comparable across six- and
                # eight-leg morphologies; three loaded feet define a support
                # plane while the remaining legs continue the crawl.
                foot_potential = sum(foot_levels)/max(1, len(self.leg_credit_ids)*self.steps)
                hand_potential = sum(hand_levels)/(2*self.steps) if self.arm_indices else 0.
                max_support_potential = max(max_support_potential, .75*foot_potential+.25*hand_potential)
                tick_dt = 10*self.model.opt.timestep
                # Only count support while the torso stays climb-upright:
                # a foot dragged up the risers during a face-plant drape
                # is a fall, not a step.
                _rot = np.empty(9)
                mujoco.mju_quat2Mat(_rot, self.data.qpos[self.base+3:self.base+7])
                _pitch = abs(math.asin(float(np.clip(-_rot[6], -1., 1.))))
                _roll = abs(math.atan2(float(_rot[7]), float(_rot[8])))
                if _pitch < min(.8, self.pitch_limit*.6) and _roll < .8:
                    for leg_i, lvl in supported.items():
                        if leg_i in self.leg_credit_ids:
                            leg_level_time[leg_i, min(self.steps, lvl)] += tick_dt
                max_lateral = max(max_lateral, abs(float(self.data.qpos[self.base+1])))
                cur_x = float(self.data.qpos[self.base])
                max_base_x = max(max_base_x, cur_x)
                # Height-gated progress: forward distance only counts while the
                # body sits near the stair height implied by its x position;
                # lunging low through a gap or tumbling off the stairs earns
                # no climb credit. Upright gate: a nose-diving torso earns no
                # progress either — 2 s launch-then-die runs farmed gated x.
                cur_z = float(self.data.qpos[self.base+2])
                expected_z_t = min(max(cur_x, 0.)/self.step_spacing, self.steps)*self.rise
                if (cur_z >= expected_z_t - .4 and _pitch < .6 and _roll < .6
                        and cur_x > max_gated_x):
                    max_gated_x = cur_x
                    peak_air_seconds = air_seconds
                    peak_stuck_seconds = stuck_seconds
                feet_x = self.data.geom_xpos[self.credit_foot_ids, 0]
                hand_supports = sum(v == self.steps for v in hand_levels)
                feet_on_top = sum(v == self.steps for v in foot_levels)
                all_on_top = (np.min(feet_x) > (self.steps-1)*self.step_spacing+.04
                              and np.max(feet_x) < (self.steps-1)*self.step_spacing+self.tread+self.landing-.04
                              and np.max(np.abs(self.data.geom_xpos[self.credit_foot_ids, 1])) < 1.16
                              and np.min(self.data.geom_xpos[self.credit_foot_ids, 2]) > self.steps*self.rise+.012
                              and feet_on_top == len(self.leg_credit_ids)
                              and (self.leg_count != 8 or hand_supports == 2))
                if all_on_top and self.data.qpos[self.base] > (self.steps-1)*self.step_spacing+.25:
                    success_hold += 10*self.model.opt.timestep
                    max_success_hold = max(max_success_hold, success_hold)
                else:
                    success_hold = 0.
            if link_slabs is not None and k % 50 == 0:
                # Link-vs-slab penetration: sample each link geom at its
                # center and capsule endpoints, measure point-to-AABB distance
                # minus the geom radius. Conservative (discrete samples) but
                # cheap enough to run inside CEM rollouts.
                pos = self.data.geom_xpos[self._link_ids]
                zax = self.data.geom_xmat[self._link_ids][:, [2, 5, 8]]
                pts = np.concatenate((pos,
                                      pos + zax * self._link_hls[:, None],
                                      pos - zax * self._link_hls[:, None]))
                r = np.tile(self._link_rads, 3)
                xa = link_slabs[:, 0][None, :]
                xb = link_slabs[:, 1][None, :]
                zb = link_slabs[:, 2][None, :]
                zt = link_slabs[:, 3][None, :]
                cx = np.clip(pts[:, 0:1], xa, xb)
                cy = np.clip(pts[:, 1:2], -1.2, 1.2)
                cz = np.clip(pts[:, 2:3], zb, zt)
                dist = np.sqrt((pts[:, 0:1]-cx)**2 + (pts[:, 1:2]-cy)**2
                               + (pts[:, 2:3]-cz)**2)
                dmin = dist.min(axis=1).reshape(3, -1).min(axis=0)
                link_pen = float(np.max(self._link_rads - dmin))
                if link_pen > max_link_penetration:
                    max_link_penetration = link_pen
                if active == len(warm_segments) and link_pen > max_link_penetration_tail:
                    max_link_penetration_tail = link_pen
            if terrain and k % stuck_window == 0 and k > 0:
                # Stuck-time metric: ~1s windows with <4mm body-x progress while
                # the body is still up count as stalled crawling. Tail-expert
                # region only — warm replays are frozen trajectories every
                # candidate shares, so their stalls are a constant offset that
                # would deadlock both CEM ranking and freeze gating.
                cur_z_s = float(self.data.qpos[self.base+2])
                if (active == len(warm_segments)
                        and stuck_ref_x is not None
                        and cur_z_s > self.initial_body_z * .4
                        and float(self.data.qpos[self.base]) - stuck_ref_x < .004):
                    stuck_seconds += (k - stuck_ref_k) * self.model.opt.timestep
                stuck_ref_x = float(self.data.qpos[self.base])
                stuck_ref_k = k
            if terrain and k % 100 == 0 and k > 0:
                # Contortion metric: sustained extreme body pitch while up on
                # the stairs = jammed/deformed crawling that still earns
                # progress. Tail-expert region only — warm replays are frozen
                # trajectories shared by every candidate (same constant-offset
                # problem as stuck_seconds); counting them deadlocks CEM.
                cur_rot = np.empty(9)
                mujoco.mju_quat2Mat(cur_rot, self.data.qpos[self.base+3:self.base+7])
                cur_pitch = abs(math.asin(float(np.clip(-cur_rot[6], -1, 1))))
                if (active == len(warm_segments) and cur_pitch > .8
                        and float(self.data.qpos[self.base+2]) > .5):
                    contort_seconds += 100 * self.model.opt.timestep
                cur_rot2 = np.empty(9)
                mujoco.mju_quat2Mat(cur_rot2, self.data.qpos[self.base+3:self.base+7])
                cur_roll = math.atan2(float(cur_rot2[7]), float(cur_rot2[8]))
                if (active == len(warm_segments) and abs(cur_roll) > .35
                        and float(self.data.qpos[self.base+2]) > .3):
                    roll_seconds += 100 * self.model.opt.timestep
                if (active == len(warm_segments) and cur_pitch > .7
                        and float(self.data.qpos[self.base+2]) > .3):
                    pitch_seconds += 100 * self.model.opt.timestep
            if terrain:
                # Pace metric: uniform stairs should cost ~equal time per
                # rise. Track running-max body z crossing each rise band;
                # step times far above the median are penalized below.
                z_now = float(self.data.qpos[self.base+2])
                if z_now > pace_max_z:
                    pace_max_z = z_now
                if pace_next_z is None:
                    pace_next_z = self.initial_body_z + self.rise
                while pace_max_z >= pace_next_z:
                    pace_crossings.append(t)
                    pace_next_z += self.rise
            if trace is not None and terrain and k % TRACE_EVERY == 0:
                contacted_legs = set()
                for contact in self.data.contact:
                    a, b = int(contact.geom1), int(contact.geom2)
                    if a in self.support_ids and b in self.surface_ids:
                        contacted_legs.add(self.leg_of_geom[a])
                    elif b in self.support_ids and a in self.surface_ids:
                        contacted_legs.add(self.leg_of_geom[b])
                swing_idx = getattr(gait, 'active', None)
                swing_leg_t = (self.leg_of_geom.get(int(self.gait_feet_ids[swing_idx]))
                               if swing_idx is not None else None)
                air_legs_t = [i for i in range(self.leg_count)
                              if i != swing_leg_t and i not in contacted_legs]
                frame_rotation = np.empty(9)
                mujoco.mju_quat2Mat(frame_rotation, self.data.qpos[self.base+3:self.base+7])
                trace({'t': round(t, 2),
                       'x': round(float(self.data.qpos[self.base]), 4),
                       'y': round(float(self.data.qpos[self.base+1]), 4),
                       'z': round(float(self.data.qpos[self.base+2]), 4),
                       'pitch': round(float(math.asin(float(np.clip(-frame_rotation[6], -1, 1)))), 4),
                       'roll': round(float(math.atan2(float(frame_rotation[7]), float(frame_rotation[8]))), 4),
                       'feet': np.round(self.data.geom_xpos[self.gait_feet_ids], 4).tolist(),
                       'support': {str(key): val for key, val in self.top_supports().items()},
                       'contacted': sorted(contacted_legs),
                       'air_legs': air_legs_t,
                       'active': getattr(gait, 'active', None),
                       'target': (np.round(np.asarray(gait.target, dtype=float), 4).tolist()
                                  if getattr(gait, 'target', None) is not None else None)})
            if writer and (k % frame_period == 0 or k == self.nstep - 1):
                from PIL import Image, ImageDraw
                views = [(self.renderer, "overview")]
                if self.tracking_renderer is not None:
                    views.append((self.tracking_renderer, "tracking"))
                if self.side_renderer is not None:
                    views.append((self.side_renderer, "side"))
                if self.front_renderer is not None:
                    views.append((self.front_renderer, "front"))
                image = Image.new("RGB", (self.video_width * self.video_cols,
                                          self.video_height * self.video_rows), (14, 18, 21))
                for vi, (rend, cam) in enumerate(views):
                    rend.update_scene(self.data, camera=cam)
                    image.paste(Image.fromarray(rend.render()),
                                (self.video_width * (vi % self.video_cols),
                                 self.video_height * (vi // self.video_cols)))
                draw = ImageDraw.Draw(image)
                progress = float(self.data.qpos[self.base]) - start_x
                frame_rotation = np.empty(9)
                mujoco.mju_quat2Mat(frame_rotation, self.data.qpos[self.base+3:self.base+7])
                frame_pitch = abs(math.asin(float(np.clip(-frame_rotation[6], -1, 1))))
                frame_roll = abs(math.atan2(float(frame_rotation[7]), float(frame_rotation[8])))
                state = "fall risk" if self.data.qpos[self.base+2] < .1 or max(frame_pitch, frame_roll) > .9 else "moving"
                draw.text((24, 20), f"MuJoCo  |  tread {self.tread*1000:.0f} mm  |  rise {self.rise*1000:.0f} mm  |  {self.steps} steps", font=overlay_font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(20, 25, 28))
                draw.text((24, 50), f"t={t:.1f}s   progress={progress:.2f}m   {state}", font=overlay_font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(20, 25, 28))
                # Stability inset: top-down support polygon + CoM + per-leg
                # contact forces. CoM outside the hull = tipping.
                try:
                    pw, ph = 216, 196
                    px0, py0 = self.video_width - pw - 14, 14
                    draw.rectangle([px0, py0, px0+pw, py0+ph], fill=(18, 24, 30), outline=(90, 110, 130))
                    wx0, wx1, wy0, wy1 = -.8, 3.4, -1.4, 1.4
                    def w2p(wx, wy):
                        return (px0+12+(wx-wx0)/(wx1-wx0)*(pw-24),
                                py0+12+(wy1-wy)/(wy1-wy0)*(ph-78))
                    for si in range(self.steps):
                        xa = si*self.step_spacing
                        xb = xa+self.tread+(self.landing if si == self.steps-1 else 0.)
                        shade = 52 + int(120*(si+1)/self.steps)
                        x_a, y_a = w2p(xa, -1.2); x_b, y_b = w2p(xb, 1.2)
                        draw.rectangle([min(x_a, x_b), min(y_a, y_b),
                                        max(x_a, x_b), max(y_a, y_b)],
                                       fill=(shade//3, shade//2, shade))
                    # gather robot<->stair/ground contacts with normal force
                    contacts = []
                    ef = self.data.efc_force
                    for ci in range(self.data.ncon):
                        c = self.data.contact[ci]
                        n1, n2 = self._geom_names[int(c.geom1)], self._geom_names[int(c.geom2)]
                        s1 = n1.startswith(('step', 'ground')); s2 = n2.startswith(('step', 'ground'))
                        if s1 == s2:
                            continue
                        robot = n2 if s1 else n1
                        digit = next((ch for ch in robot if ch.isdigit()), None)
                        if digit is None:
                            app = -1
                        else:
                            app = int(digit) + (0 if robot.startswith(('foot', 'toe', 'pad')) else 6)
                        addr = int(c.efc_address)
                        force = abs(float(ef[addr])) if 0 <= addr < len(ef) else 0.
                        contacts.append((float(c.pos[0]), float(c.pos[1]),
                                         min(force, 600.), app))
                    app_colors = [(120, 230, 140), (240, 220, 110), (240, 150, 110),
                                  (140, 200, 240), (170, 150, 240), (240, 240, 240),
                                  (255, 140, 240), (255, 200, 120)]
                    hull_pts = []
                    for cx, cy, f, app in contacts:
                        sx, sy = w2p(cx, cy)
                        hull_pts.append((cx, cy))
                        rad = 2. + 5.*math.sqrt(min(f, 300.)/300.)
                        col = app_colors[app] if 0 <= app < 8 else (150, 150, 150)
                        draw.ellipse([sx-rad, sy-rad, sx+rad, sy+rad],
                                     fill=col, outline=(10, 12, 14))
                    if len(hull_pts) >= 3:
                        hull = _hull2d(hull_pts)
                        draw.polygon([w2p(hx, hy) for hx, hy in hull],
                                     outline=(235, 235, 235))
                    com = self.data.subtree_com[0]
                    com_sx, com_sy = w2p(float(com[0]), float(com[1]))
                    body_sx, body_sy = w2p(float(self.data.qpos[self.base]),
                                           float(self.data.qpos[self.base+1]))
                    draw.rectangle([body_sx-3, body_sy-3, body_sx+3, body_sy+3],
                                   outline=(255, 255, 255), width=2)
                    draw.ellipse([com_sx-5, com_sy-5, com_sx+5, com_sy+5],
                                 fill=(255, 60, 220), outline=(20, 10, 16), width=2)
                    # per-appendage force bars along panel bottom
                    forces = [0.]*8
                    for _, _, f, app in contacts:
                        if 0 <= app < 8:
                            forces[app] += f
                    fmax = max(forces) or 1.
                    bar_y = py0 + ph - 40
                    for ai, fv in enumerate(forces):
                        bx = px0 + 14 + ai*24
                        bh = min(34., 34.*fv/fmax)
                        draw.rectangle([bx, bar_y+34-bh, bx+16, bar_y+34],
                                       fill=app_colors[ai])
                    draw.text((px0+10, py0+ph-64),
                              f"CoM ({com[0]:.2f},{com[1]:.2f}) z={com[2]:.2f}  sup={len(contacts)}  F={sum(f for _,_,f,_ in contacts):.0f}N",
                              font=overlay_font, fill=(255, 255, 255),
                              stroke_width=1, stroke_fill=(10, 12, 14))
                except Exception:
                    pass
                frame = np.asarray(image)
                writer.send(np.ascontiguousarray(frame).tobytes())
            if self.viewer:
                self.viewer.sync()
                time.sleep(self.model.opt.timestep)
            if not np.isfinite(self.data.qpos).all():
                fall_event = True
                break
            q = self.data.qpos[self.base+3:self.base+7]
            current_rotation = np.empty(9)
            mujoco.mju_quat2Mat(current_rotation, q)
            current_pitch = abs(math.asin(float(np.clip(-current_rotation[6], -1, 1))))
            current_roll = abs(math.atan2(float(current_rotation[7]), float(current_rotation[8])))
            current_z = float(self.data.qpos[self.base+2])
            if current_z < .1 or current_z > self.height_ceiling or current_pitch > max(.9, self.pitch_limit+.15) or current_roll > .9:
                fall_event = True
                break
            if terrain and abs(float(self.data.qpos[self.base+1])) > .60:
                fall_event = True
                break
            if max_success_hold >= 3.:
                break
        x, z = float(self.data.qpos[self.base]), float(self.data.qpos[self.base+2])
        quat = self.data.qpos[self.base+3:self.base+7]
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, quat)
        pitch = abs(math.asin(float(np.clip(-rot[6], -1, 1))))
        roll = abs(math.atan2(float(rot[7]), float(rot[8])))
        time_used = (k+1) * self.model.opt.timestep
        fallen = fall_event or z < .1 or z > self.height_ceiling or pitch > max(.9, self.pitch_limit+.15) or roll > .9
        # Credit a step level only where some foot shouldered it with loaded
        # contact for at least a second; alternating feet each earn their own.
        for leg_i in range(leg_level_time.shape[0]):
            for lvl in range(self.steps, 0, -1):
                if leg_level_time[leg_i, lvl] >= 1.0:
                    if lvl > max_supported_step:
                        max_supported_step = lvl
                    break
        climb_reward = sum(max(0.0, min(z-BODY_Z, step*self.rise*.7))
                           for step in range(1, self.steps+1)
                           if x > (step-1)*self.step_spacing+.08)
        score = (x - start_x) + 6 * climb_reward + .2 * min(z, .5) - 1.5 * pitch - 1.5 * roll - max(0, .30-z) * 4 - (3 if fallen else 0)
        airborne_ratio = air_seconds/max(.001, time_used)
        if not terrain:
            # Flat walking should remain a walk, not a series of ballistic hops.
            # A deliberate leg swing can briefly leave only three feet down, so
            # tolerate a modest support deficit but heavily discourage full-flight
            # pronking and sideways drift.
            score -= 2.0*max_lateral + 5.0*max(0., airborne_ratio-.30)
        if terrain:
            force_mean = force_sum / max(1, force_steps)
            # Early termination is charged the stall time it dodged: dying at
            # t=0 costs roughly stuck_penalty*seconds on top of the flat -2,
            # so instant self-destruct can never outscore a real attempt.
            early_death = (2 + self.stuck_penalty*max(0., self.seconds-time_used)
                           if fallen else 0)
            score = (self.progress_weight*(max_gated_x-start_x) + 1.5*max_supported_step + .15*max_feet_on_steps
                     + .8*max_foot_contacts + .2*max_hand_contacts + 4.*max_foot_proximity
                     + .5*max_hand_proximity
                     + .7*min(max(0., z-BODY_Z), self.steps*self.rise)
                     - .7*max_lateral - .6*pitch - .8*roll - early_death
                     + (10 if max_success_hold >= 3. and not fallen else 0)
                     - self.torque_weight*(.15*float(force_mean.max()) + .05*float(force_peak.max())))
            # Penalize forward falls: peak x implies a stair height the final
            # body z must roughly match, otherwise tumbling off the stairs
            # farms free progress_m without climbing.
            expected_z = min(max(max_gated_x, 0.)/self.step_spacing, self.steps)*self.rise
            score -= 2.*max(0., expected_z - z - .5)
            if len(pace_crossings) >= 3:
                step_times = [pace_crossings[0]] + [
                    b - a for a, b in zip(pace_crossings, pace_crossings[1:])]
                med = sorted(step_times)[len(step_times)//2]
                pace_excess = sum(max(0., st - 2.*med) for st in step_times)
                # Impossible climb rate: a 0.25 m rise cannot be crossed in
                # under ~2 s without a physics launch/explosion. step_times[0]
                # is the absolute first-crossing time, not an interval.
                launch_excess = sum(max(0., 2.0 - st) for st in step_times[1:])
            score -= (self.penetration_penalty*max_penetration_tail
                      + self.link_penetration_penalty*max_link_penetration_tail
                      + self.stuck_penalty*stuck_seconds
                      + self.pace_penalty*pace_excess
                      + self.launch_penalty*launch_excess
                      + self.contort_penalty*contort_seconds
                      + self.air_penalty*air_seconds
                      + self.roll_penalty*roll_seconds
                      + self.pitch_penalty*pitch_seconds)
            if not fallen:
                # Survival credit, gated by forward progress: only a robot
                # that stays up AND covers ground banks the full +0.1/s.
                # Standing still keeps a thin edge over suicide (~-51 vs
                # -62) but loses to any mobile survivor.
                score += .1*time_used * min(1., max(0., max_gated_x-start_x)/.5)
        if terrain and (self.summit_gait or len(params) > len(TERRAIN_NAMES)):
            score += 1.2*max_support_potential + .8*sum(self.top_supports().values())/self.leg_count + self.progress_weight*.5*(x-start_x) - (2 if fallen else 0)
        info = {"progress_m": round(x-start_x, 3), "peak_progress_m": round(max_base_x-start_x, 3), "peak_climb_m": round(max_gated_x-start_x, 3), "base_height_m": round(z, 3), "pitch_rad": round(pitch, 3), "roll_rad": round(roll, 3), "max_supported_step": int(max_supported_step), "max_feet_on_steps": int(max_feet_on_steps), "max_foot_contacts": int(max_foot_contacts), "max_hand_contacts": int(max_hand_contacts), "max_foot_proximity": round(max_foot_proximity, 3), "max_hand_proximity": round(max_hand_proximity, 3), "max_penetration_m": round(max_penetration, 4), "max_link_penetration_m": round(max_link_penetration, 4), "max_penetration_tail_m": round(max_penetration_tail, 4), "max_link_penetration_tail_m": round(max_link_penetration_tail, 4), "stuck_seconds": round(stuck_seconds, 1), "pace_excess_s": round(pace_excess, 1), "launch_excess_s": round(launch_excess, 1), "contort_seconds": round(contort_seconds, 1), "roll_seconds": round(roll_seconds, 1), "pitch_seconds": round(pitch_seconds, 1), "air_seconds": round(air_seconds, 1), "air_seconds_at_peak": round(peak_air_seconds, 1), "stuck_seconds_at_peak": round(peak_stuck_seconds, 1), "step_times_s": [round(s, 1) for s in step_times] if len(pace_crossings) >= 3 else [], "success": bool(max_success_hold >= 3. and not fallen), "top_support_hold_s": round(max_success_hold, 3), "lateral_m": round(float(self.data.qpos[self.base+1]), 3), "max_lateral_m": round(max_lateral, 3), "airborne_ratio": round(airborne_ratio, 3), "support_potential": round(max_support_potential, 3), "sim_seconds": round(time_used, 2), "fallen": bool(fallen)}
        if terrain:
            info["force_mean_Nm"] = round(float(force_mean.max()), 2)
            info["force_peak_Nm"] = round(float(force_peak.max()), 2)
        if writer:
            writer.close()
            self.renderer.close()
            for rend in (self.tracking_renderer, self.side_renderer, self.front_renderer):
                if rend is not None:
                    rend.close()
        return score, info

    def foot_on_surface(self, leg):
        """True while the leg's foot geom is in contact with any terrain geom.

        Used by the gait's touchdown gate; unlike top_supports it accepts the
        flat ground and does not require a loaded tread-top contact."""
        if leg is None or leg >= len(self.gait_feet_ids):
            return True
        g = int(self.gait_feet_ids[leg])
        for contact in self.data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if (a == g and b in self.surface_ids) or (b == g and a in self.surface_ids):
                return True
        return False

    def top_supports(self):
        """Actual loaded foot contacts on horizontal step tops, excluding risers.

        Hook toes count for the leg they belong to, so a clawed foot standing
        on its toe is still one support; snagging a slab's side or bottom
        corner fails the top-plane window and is not a support.
        """
        supports = {}
        for index, contact in enumerate(self.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.step_ids and b in self.support_ids:
                step, foot = a, b
            elif b in self.step_ids and a in self.support_ids:
                step, foot = b, a
            else:
                continue
            level = self.step_ids[step]
            if abs(contact.frame[2]) < .9 or abs(contact.pos[2]-level*self.rise) > .015:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, index, force)
            if force[0] > 1.:
                supports[self.leg_of_geom[foot]] = level
        return supports

    def support_counts(self):
        supports = self.top_supports()
        return (sum(i in self.leg_credit_ids for i in supports),
                sum(i not in self.leg_credit_ids for i in supports))

    def close(self):
        if self.viewer:
            self.viewer.close()


_WORKER_ENV = None


def _init_search_worker(tread, rise, steps, seconds, landing=0., efforts=(6, 15, 15), travel=(.9, .8), low_reach_cap=.40, torque_weight=1., mass_scale=1., pitch_limit=.72, open_risers=False, foot_friction=1.1, servo_kp=30., hook_feet=False, upper_length=.175, lower_length=LOWER, summit_gait=False, contact_gait=False, rear_home_scale=.7, slope_home=False, horizontal_scale=1., step_levels=1, simultaneous_levels=False, foot_forward=0., leg_count=6, tread_gap=0., quad_arms=False, real_quad=False):
    global _WORKER_ENV
    _WORKER_ENV = StairEnv(tread, rise, steps, seconds, landing=landing, efforts=efforts, travel=travel, low_reach_cap=low_reach_cap, torque_weight=torque_weight, mass_scale=mass_scale, pitch_limit=pitch_limit, open_risers=open_risers, foot_friction=foot_friction, servo_kp=servo_kp, hook_feet=hook_feet, upper_length=upper_length, lower_length=lower_length, summit_gait=summit_gait, contact_gait=contact_gait, rear_home_scale=rear_home_scale, slope_home=slope_home, horizontal_scale=horizontal_scale, step_levels=step_levels, simultaneous_levels=simultaneous_levels, foot_forward=foot_forward, leg_count=leg_count, tread_gap=tread_gap, quad_arms=quad_arms, real_quad=real_quad)


def _search_rollout(parameters):
    params, terrain = parameters
    score, info = _WORKER_ENV.rollout(params, terrain=terrain)
    return score, params, info


def _save_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temporary.replace(path)


def train(args):
    terrain = args.method == 'terrain'
    if args.real_quad:
        args.leg_count = 4
    efforts = (args.effort_yaw, args.effort_hip, args.effort_knee)
    travel = (args.travel_hip, args.travel_knee)
    env = StairEnv(args.tread, args.rise, args.steps, args.seconds, landing=args.landing, efforts=efforts, travel=travel, low_reach_cap=args.low_reach_cap, torque_weight=args.torque_weight, mass_scale=args.mass_scale, pitch_limit=args.pitch_limit, open_risers=not args.solid_stairs, foot_friction=args.foot_friction, servo_kp=args.servo_kp, hook_feet=args.hook_feet, upper_length=args.upper_length, lower_length=args.lower_length, summit_gait=args.summit_gait, contact_gait=args.contact_gait, rear_home_scale=args.rear_home_scale, slope_home=args.slope_home, horizontal_scale=args.horizontal_scale, step_levels=args.step_levels, simultaneous_levels=args.simultaneous_levels, foot_forward=args.foot_forward, leg_count=args.leg_count, tread_gap=args.tread_gap, quad_arms=args.quad_arms, real_quad=args.real_quad)
    rng = np.random.default_rng(args.seed)
    mean = np.array([0, math.pi, 0, math.pi, math.pi, 0, .45, .5, .35, .7, .22], dtype=float)
    # Compact search over 11 gait values: 6 leg phases, three amplitudes, frequency, stance lift.
    scale = np.array([.45]*6 + [.3, .3, .22, .25, .18])
    if terrain:
        mean, scale = TERRAIN_MEAN.copy(), TERRAIN_SCALE.copy()
        bounds_low, bounds_high, scale_floor = TERRAIN_LOW, TERRAIN_HIGH, TERRAIN_SCALE
        if args.staged:
            mean, scale = STAGE_MEAN.copy(), STAGE_SCALE.copy()
            bounds_low, bounds_high, scale_floor = STAGE_LOW, STAGE_HIGH, STAGE_SCALE
        if args.leg_count == 4 or args.quad_arms:
            # A quadruped's stance polygon is smaller and its legs fold if the
            # body hangs at hexapod height, so seed the search in the taller
            # stable regime and let body_height explore above the hex cap.
            mean, scale = mean.copy(), scale.copy()
            bounds_low, bounds_high = bounds_low.copy(), bounds_high.copy()
            mean[2] = max(mean[2], .40)
            bounds_high[2] = max(bounds_high[2], .55)
            scale[2] = max(scale[2], .06)
    best = (-1e9, None, None)
    history = []
    if args.resume:
        previous = json.loads(Path(args.resume).read_text(encoding='utf-8'))
        if previous.get('controller', 'sine') != args.method:
            raise ValueError('Resume controller type does not match --method')
        mean = np.asarray(previous['parameters'], dtype=float)
        if terrain and args.staged and len(TERRAIN_NAMES) <= len(mean) < len(STAGE_NAMES):
            mean = np.concatenate((mean, STAGE_DEFAULT[len(mean)-len(TERRAIN_NAMES):]))
        if mean.shape != ((len(STAGE_NAMES) if args.staged else len(TERRAIN_NAMES)) if terrain else 11,) or not np.isfinite(mean).all():
            raise ValueError('Resume policy parameter count does not match controller')
        score, info = env.rollout(mean, terrain=terrain)
        best = (score, mean.copy(), info)
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_init_search_worker,
                               initargs=(args.tread, args.rise, args.steps, args.seconds, args.landing, efforts, travel, args.low_reach_cap, args.torque_weight, args.mass_scale, args.pitch_limit, not args.solid_stairs, args.foot_friction, args.servo_kp, args.hook_feet, args.upper_length, args.lower_length, args.summit_gait, args.contact_gait, args.rear_home_scale, args.slope_home, args.horizontal_scale, args.step_levels, args.simultaneous_levels, args.foot_forward, args.leg_count, args.tread_gap, args.quad_arms, args.real_quad)) if args.workers > 1 else None
    started = time.monotonic()
    for generation in range(args.generations):
        candidates = mean + rng.normal(size=(args.population, len(mean))) * scale
        if terrain and args.summit_only:
            candidates[:, :len(TERRAIN_NAMES)] = mean[:len(TERRAIN_NAMES)]
        if terrain:
            candidates = np.clip(candidates, bounds_low, bounds_high)
        else:
            candidates[:, :6] = np.mod(candidates[:, :6], 2*math.pi)
            candidates[:, 6:9] = np.clip(candidates[:, 6:9], .03, .8)
            candidates[:, 9] = np.clip(candidates[:, 9], .35, 1.8)
            candidates[:, 10] = np.clip(candidates[:, 10], 0, .45)
        if best[1] is not None:
            candidates[0] = best[1]
        if pool:
            outcomes = list(pool.map(_search_rollout, ((p, terrain) for p in candidates)))
        else:
            outcomes = []
            for p in candidates:
                score, info = env.rollout(p, terrain=terrain)
                outcomes.append((score, p, info))
        outcomes.sort(key=lambda x: x[0], reverse=True)
        elite = outcomes[:max(2, args.population//5)]
        mean = np.mean([x[1] for x in elite], axis=0)
        if terrain:
            scale = np.maximum(.6*scale+.4*np.std([x[1] for x in elite], axis=0), scale_floor*.15)
        else:
            mean[:6] = np.angle(np.mean(np.exp(1j*np.array([x[1][:6] for x in elite])), axis=0)) % (2*math.pi)
            scale *= .88
        if outcomes[0][0] > best[0]: best = outcomes[0]
        history.append({'generation': generation + 1, 'best_score': float(best[0]),
                        **best[2], 'elapsed_seconds': round(time.monotonic() - started, 1)})
        _save_json(args.output, {'status': 'training', 'parameters': best[1].tolist(),
                   'score': float(best[0]), 'tread_m': args.tread, 'tread_gap_m': args.tread_gap, 'rise_m': args.rise,
                   'steps': args.steps, 'landing_m': args.landing, 'controller': args.method,
                   'open_risers': not args.solid_stairs,
                   'tread_thickness_m_assumed': min(.02, args.rise) if not args.solid_stairs else None,
                   'efforts_Nm': {'yaw': efforts[0], 'hip': efforts[1], 'knee': efforts[2]},
                   'joint_travel_rad': {'hip': travel[0], 'knee': travel[1]},
                   'low_reach_cap_m': args.low_reach_cap,
                   'torque_weight': args.torque_weight,
                   'upper_length_m': args.upper_length, 'lower_length_m': args.lower_length,
                   'horizontal_scale': args.horizontal_scale, 'step_levels': args.step_levels, 'simultaneous_levels': args.simultaneous_levels, 'foot_forward_m': args.foot_forward, 'slope_home': args.slope_home, 'summit_gait': args.summit_gait, 'contact_gait': args.contact_gait, 'rear_home_scale': args.rear_home_scale, 'pitch_limit_rad': args.pitch_limit,
                   'mass_scale': args.mass_scale, 'leg_count': args.leg_count, 'real_quad': bool(args.real_quad), 'foot_friction': args.foot_friction,
                   'servo_kp': args.servo_kp, 'hook_feet': args.hook_feet,
                   'start_x_m': START_X, 'history': history})
        print(f"generation {generation+1}/{args.generations}: best_score={best[0]:.3f} progress={best[2]['progress_m']:.3f}m fallen={best[2]['fallen']}", flush=True)
    if pool:
        pool.shutdown()
    score, params, _ = best
    final_rolls = [env.rollout(params, terrain=terrain)[1] for _ in range(5)]
    start_x = START_X
    required_progress = -start_x + (args.steps-1)*(args.tread+args.tread_gap) + args.tread + .15
    result = {"score": round(float(score), 4), "parameters": params.tolist(), "start_x_m": START_X, "tread_m": args.tread, "rise_m": args.rise, "steps": args.steps, "required_progress_m": round(required_progress, 3), "repeat_trials": final_rolls, "full_traverse_rate": sum(x["progress_m"] >= required_progress and not x["fallen"] for x in final_rolls)/len(final_rolls), "caveat": "Simulation only. Not a hardware stair-climbing or torque validation."}
    result['training'] = {
        'method': 'cross-entropy gait parameter search',
        'seed': args.seed, 'generations': args.generations,
        'population': args.population, 'seconds': args.seconds,
        'workers': args.workers, 'resume_policy': args.resume,
        'wall_seconds': round(time.monotonic() - started, 2),
        'created_at': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(),
        'packages': {name: version(name) for name in ('mujoco', 'numpy')},
        'mass_kg_assumed': float(env.model.body_mass.sum()),
        'actuator_limits_Nm_assumed': {'yaw': efforts[0], 'hip': efforts[1], 'knee': efforts[2]},
        'joint_travel_rad_assumed': {'hip': travel[0], 'knee': travel[1]},
        'low_reach_cap_m': args.low_reach_cap,
        'torque_weight': args.torque_weight,
        'mass_scale': args.mass_scale,
        'tread_depth_user_confirmed': args.tread == .18,
        'metric_note': 'Repeated deterministic rollouts; horizontal progress and fall checks only, not full-foot support or hardware acceptance.',
    }
    result['open_risers'] = not args.solid_stairs
    result['tread_gap_m'] = args.tread_gap
    result['tread_thickness_m_assumed'] = min(.02, args.rise) if result['open_risers'] else None
    result['history'] = history
    result['controller'] = args.method
    result['landing_m'] = args.landing
    result['efforts_Nm'] = {'yaw': efforts[0], 'hip': efforts[1], 'knee': efforts[2]}
    result['joint_travel_rad'] = {'hip': travel[0], 'knee': travel[1]}
    result['low_reach_cap_m'] = args.low_reach_cap
    result['pitch_limit_rad'] = args.pitch_limit
    result['foot_friction'] = args.foot_friction
    result['servo_kp'] = args.servo_kp
    result['hook_feet'] = bool(args.hook_feet)
    result['upper_length_m'] = args.upper_length
    result['lower_length_m'] = args.lower_length
    result['summit_gait'] = args.summit_gait
    result['horizontal_scale'] = args.horizontal_scale
    result['step_levels'] = args.step_levels
    result['simultaneous_levels'] = args.simultaneous_levels
    result['foot_forward_m'] = args.foot_forward
    result['slope_home'] = args.slope_home
    result['contact_gait'] = args.contact_gait
    result['rear_home_scale'] = args.rear_home_scale
    result['mass_scale'] = args.mass_scale
    result['leg_count'] = args.leg_count
    result['real_quad'] = bool(args.real_quad)
    result['success_hold_required_s'] = 3.
    result['controller_revision'] = 'contact-summit-v2'
    result['support_success_rate'] = sum(x['success'] for x in final_rolls)/len(final_rolls)
    if terrain:
        result['parameter_names'] = STAGE_NAMES if args.staged else TERRAIN_NAMES
        required_contacts = 2 if args.leg_count != 6 else 3
        result['training']['metric_note'] = f'Success requires all {args.leg_count} feet beyond the final riser and at top height, at least {required_contacts} loaded top contacts and three seconds of sustained support. Known simulated terrain, not SLAM or hardware acceptance.'
    result['status'] = 'complete'
    _save_json(args.output, result)
    print(json.dumps(result, indent=2))
    env.close()


def result_efforts(result) -> tuple:
    """Effort limits a policy was trained under; legacy policies used the defaults."""
    stored = result.get('efforts_Nm')
    if stored:
        return (stored['yaw'], stored['hip'], stored['knee'])
    return (6, 15, 15)


def result_travel(result) -> tuple:
    """Joint travel a policy was trained under; legacy policies used the defaults."""
    stored = result.get('joint_travel_rad')
    if stored:
        return (stored['hip'], stored['knee'])
    return (.9, .8)


def result_low_cap(result) -> float:
    """Low-foot reach cap a policy was trained under; legacy policies used the default."""
    return float(result.get('low_reach_cap_m', .40))


def result_pitch_limit(result) -> float:
    """Body pitch limit a policy was trained under; legacy policies used the default."""
    return float(result.get('pitch_limit_rad', .72))


def result_foot_friction(result) -> float:
    """Foot sliding friction a policy was trained under; legacy policies used the default."""
    return float(result.get('foot_friction', 1.1))


def result_servo_kp(result) -> float:
    """Position servo stiffness a policy was trained under; legacy policies used the default."""
    return float(result.get('servo_kp', 30.))


def result_hook_feet(result) -> bool:
    """Whether a policy was trained with hook toe geoms; legacy policies used plain spheres."""
    return bool(result.get('hook_feet', False))


def view(args):
    result = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    env = StairEnv(args.tread or result["tread_m"], args.rise or result["rise_m"], args.steps or result["steps"], args.seconds, True, landing=result.get('landing_m', 0.), efforts=result_efforts(result), travel=result_travel(result), low_reach_cap=result_low_cap(result), mass_scale=result.get('mass_scale', 1.), pitch_limit=result_pitch_limit(result), open_risers=result.get('open_risers', False), foot_friction=result_foot_friction(result), servo_kp=result_servo_kp(result), hook_feet=result_hook_feet(result), upper_length=result.get('upper_length_m', .175), lower_length=result.get('lower_length_m', LOWER), summit_gait=result.get('summit_gait', False), contact_gait=result.get('contact_gait', False), rear_home_scale=result.get('rear_home_scale', .7), slope_home=result.get('slope_home', False), horizontal_scale=result.get('horizontal_scale', 1.), step_levels=result.get('step_levels', 1), simultaneous_levels=result.get('simultaneous_levels', False), foot_forward=result.get('foot_forward_m', 0.), leg_count=result.get('leg_count', 6), tread_gap=result.get('tread_gap_m', 0.), real_quad=result.get('real_quad', False))
    _, info = env.rollout(np.asarray(result["parameters"]), terrain=result.get('controller') == 'terrain')
    print(json.dumps(info, indent=2))
    env.close()


def evaluate(args):
    result = json.loads(Path(args.policy).read_text(encoding='utf-8'))
    tread = args.tread if args.tread is not None else result['tread_m']
    rise = args.rise if args.rise is not None else result['rise_m']
    steps = args.steps if args.steps is not None else result['steps']
    env = StairEnv(tread, rise, steps, args.seconds, landing=result.get('landing_m', 0.), efforts=result_efforts(result), travel=result_travel(result), low_reach_cap=result_low_cap(result), mass_scale=args.mass_scale if args.mass_scale != 1. else result.get('mass_scale', 1.), pitch_limit=result_pitch_limit(result), open_risers=result.get('open_risers', False), foot_friction=result_foot_friction(result), servo_kp=result_servo_kp(result), hook_feet=result_hook_feet(result), upper_length=result.get('upper_length_m', .175), lower_length=result.get('lower_length_m', LOWER), summit_gait=result.get('summit_gait', False), contact_gait=result.get('contact_gait', False), rear_home_scale=result.get('rear_home_scale', .7), slope_home=result.get('slope_home', False), horizontal_scale=result.get('horizontal_scale', 1.), step_levels=result.get('step_levels', 1), simultaneous_levels=result.get('simultaneous_levels', False), foot_forward=result.get('foot_forward_m', 0.), leg_count=result.get('leg_count', 6), tread_gap=result.get('tread_gap_m', 0.), real_quad=result.get('real_quad', False))
    try:
        trials = [env.rollout(np.asarray(result['parameters'], dtype=float), terrain=result.get('controller') == 'terrain')[1] for _ in range(args.trials)]
    finally:
        env.close()
    tread_gap = result.get('tread_gap_m', 0.)
    required_progress = -START_X + (steps-1)*(tread+tread_gap) + tread + .15
    report = {
        'open_risers': result.get('open_risers', False),
        'policy': Path(args.policy).as_posix(), 'rise_m': rise,
        'tread_m': tread, 'tread_gap_m': tread_gap, 'steps': steps, 'seconds': args.seconds,
        'controller': result.get('controller', 'sine'), 'landing_m': result.get('landing_m', 0.),
        'mass_scale': env.mass_scale,
        'leg_count': env.leg_count,
        'upper_length_m': env.upper_length, 'lower_length_m': env.lower_length,
        'summit_gait': env.summit_gait,
        'mass_kg': round(float(env.model.body_mass.sum()), 3),
        'efforts_Nm': dict(zip(('yaw', 'hip', 'knee'), result_efforts(result))),
        'joint_travel_rad': dict(zip(('hip', 'knee'), result_travel(result))),
        'low_reach_cap_m': result_low_cap(result),
        'support_success_rate': sum(t['success'] for t in trials)/len(trials),
        'required_progress_m': round(required_progress, 3),
        'repeat_trials': trials,
        'full_traverse_rate': sum(t['progress_m'] >= required_progress and not t['fallen'] for t in trials) / len(trials),
        'caveat': 'Deterministic simulation screening only. Horizontal progress does not certify full-foot support, robustness, hardware torque or stair-climbing acceptance.',
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


def record(args):
    result = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    env = StairEnv(args.tread or result["tread_m"], args.rise or result["rise_m"], args.steps or result["steps"], args.seconds, record_path=args.output, landing=result.get('landing_m', 0.), efforts=result_efforts(result), travel=result_travel(result), low_reach_cap=result_low_cap(result), mass_scale=result.get('mass_scale', 1.), pitch_limit=result_pitch_limit(result), open_risers=result.get('open_risers', False), foot_friction=result_foot_friction(result), servo_kp=result_servo_kp(result), hook_feet=result_hook_feet(result), upper_length=result.get('upper_length_m', .175), lower_length=result.get('lower_length_m', LOWER), summit_gait=result.get('summit_gait', False), contact_gait=result.get('contact_gait', False), rear_home_scale=result.get('rear_home_scale', .7), slope_home=result.get('slope_home', False), horizontal_scale=result.get('horizontal_scale', 1.), step_levels=result.get('step_levels', 1), simultaneous_levels=result.get('simultaneous_levels', False), foot_forward=result.get('foot_forward_m', 0.), leg_count=result.get('leg_count', 6), tread_gap=result.get('tread_gap_m', 0.), real_quad=result.get('real_quad', False))
    _, info = env.rollout(np.asarray(result["parameters"]), terrain=result.get('controller') == 'terrain')
    print(json.dumps({"video": str(Path(args.output).resolve()), **info}, indent=2))
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--tread", type=float, default=.18, help="stair tread depth in metres")
    train_parser.add_argument('--tread-gap', type=float, default=0., help='clear horizontal gap between successive tread boards in metres')
    train_parser.add_argument("--rise", type=float, default=.25, help="stair height in metres")
    train_parser.add_argument("--solid-stairs", action="store_true", help="use historical solid stair blocks instead of open risers")
    train_parser.add_argument("--steps", type=int, default=3)
    train_parser.add_argument('--method', choices=('sine', 'terrain'), default='sine')
    train_parser.add_argument('--landing', type=float, default=0., help='extra top landing length in metres; an explicit terrain assumption')
    train_parser.add_argument('--effort-yaw', type=float, default=6., help='yaw servo effort limit in N.m')
    train_parser.add_argument('--effort-hip', type=float, default=15., help='hip servo effort limit in N.m')
    train_parser.add_argument('--effort-knee', type=float, default=15., help='knee servo effort limit in N.m')
    train_parser.add_argument('--travel-hip', type=float, default=.9, help='hip joint travel in radians')
    train_parser.add_argument('--travel-knee', type=float, default=.8, help='knee joint travel in radians')
    train_parser.add_argument('--low-reach-cap', type=float, default=.40, help='body height cap above the lowest stance foot in metres')
    train_parser.add_argument('--torque-weight', type=float, default=1., help='weight of the mean/peak joint force penalty in the terrain score')
    train_parser.add_argument('--mass-scale', type=float, default=1., help='uniform mass scaling of the model for light-build studies')
    train_parser.add_argument('--pitch-limit', type=float, default=.72, help='max nose-down body pitch in radians the controller may request')
    train_parser.add_argument('--foot-friction', type=float, default=1.1, help='foot sphere sliding friction coefficient (rubber pad studies)')
    train_parser.add_argument('--servo-kp', type=float, default=30., help='position servo stiffness kp shared by all 18 joints')
    train_parser.add_argument('--upper-length', type=float, default=.175)
    train_parser.add_argument('--lower-length', type=float, default=LOWER)
    train_parser.add_argument('--summit-only', action='store_true', help='freeze approach policy and search only summit parameters; requires --staged')
    train_parser.add_argument('--staged', action='store_true', help='learn separate posture parameters for summit transfer')
    train_parser.add_argument('--horizontal-scale', type=float, default=1., help='scale front-to-rear body and leg spacing while preserving lateral stance width')
    train_parser.add_argument('--step-levels', type=int, default=1, help='maximum stair levels each swing may advance')
    train_parser.add_argument('--simultaneous-levels', action='store_true', help='allow leg groups to advance two stair levels without waiting for the adjacent group')
    train_parser.add_argument('--foot-forward', type=float, default=0., help='extend the foot contact point forward along the shin in metres')
    train_parser.add_argument('--leg-count', type=int, choices=(4, 6, 8), default=6, help='simulate four, six or eight legs')
    train_parser.add_argument('--real-quad', action='store_true', help='use the physical quadruped geometry (4 legs, 110/220 mm nominal limbs)')
    train_parser.add_argument('--quad-arms', action='store_true', help='six-limb layout: four walking legs plus two arm outriggers (18 servos)')
    train_parser.add_argument('--slope-home', action='store_true')
    train_parser.add_argument('--contact-gait', action='store_true')
    train_parser.add_argument('--rear-home-scale', type=float, default=.7)
    train_parser.add_argument('--summit-gait', action='store_true')
    train_parser.add_argument('--hook-feet', action='store_true', help='add hook toe geoms under the feet for open-riser edge snagging')
    train_parser.add_argument("--seconds", type=float, default=5)
    train_parser.add_argument("--generations", type=int, default=8)
    train_parser.add_argument("--population", type=int, default=20)
    train_parser.add_argument("--seed", type=int, default=7)
    train_parser.add_argument('--workers', type=int, default=1, help='parallel CPU rollout processes')
    train_parser.add_argument('--resume', help='start search from an existing policy; re-score in this terrain')
    train_parser.add_argument("--output", default=str(ROOT / "runs" / "250mm-open-180mm.json"))
    train_parser.set_defaults(func=train)
    view_parser = sub.add_parser("view")
    view_parser.add_argument("--policy", default=str(ROOT / "trained_gait.json"))
    view_parser.add_argument("--tread", type=float)
    view_parser.add_argument("--rise", type=float)
    view_parser.add_argument("--steps", type=int)
    view_parser.add_argument("--seconds", type=float, default=8)
    view_parser.set_defaults(func=view)
    record_parser = sub.add_parser("record", help="render a MuJoCo rollout to an MP4 video")
    record_parser.add_argument("--policy", default=str(ROOT / "trained_gait.json"))
    record_parser.add_argument("--output", default=str(ROOT / "stair-climb-demo.mp4"))
    record_parser.add_argument("--tread", type=float)
    record_parser.add_argument("--rise", type=float)
    record_parser.add_argument("--steps", type=int)
    record_parser.add_argument("--seconds", type=float, default=12)
    record_parser.set_defaults(func=record)
    evaluate_parser = sub.add_parser('evaluate', help='headless repeated policy evaluation; no training')
    evaluate_parser.add_argument('--policy', default=str(ROOT / 'trained_gait.json'))
    evaluate_parser.add_argument('--tread', type=float)
    evaluate_parser.add_argument('--rise', type=float)
    evaluate_parser.add_argument('--steps', type=int)
    evaluate_parser.add_argument('--seconds', type=float, default=8)
    evaluate_parser.add_argument('--trials', type=int, default=5)
    evaluate_parser.add_argument('--mass-scale', type=float, default=1., help='uniform mass scaling of the model for light-build studies')
    evaluate_parser.add_argument('--output')
    evaluate_parser.set_defaults(func=evaluate)
    args = parser.parse_args()
    if getattr(args, 'landing', 0.) < 0 or not math.isfinite(getattr(args, 'landing', 0.)):
        parser.error('--landing must be finite and nonnegative')
    for field in ('tread', 'rise', 'seconds', 'upper_length', 'lower_length', 'horizontal_scale'):
        value = getattr(args, field, None)
        invalid = value is not None and (not math.isfinite(value) or (field == 'rise' and value < 0) or (field != 'rise' and value <= 0))
        if invalid:
            parser.error('--rise must be finite and nonnegative' if field == 'rise' else f'--{field} must be finite and positive')
    if getattr(args, 'steps', None) is not None and getattr(args, 'rise', None) is not None and args.steps > 0 and args.rise <= 0:
        parser.error('--rise must be positive when --steps is nonzero')
    if getattr(args, 'tread_gap', 0.) < 0 or not math.isfinite(getattr(args, 'tread_gap', 0.)):
        parser.error('--tread-gap must be finite and nonnegative')
    for field in ('steps', 'generations', 'population', 'trials', 'workers'):
        value = getattr(args, field, None)
        minimum = 2 if field == 'population' else (0 if field == 'steps' else 1)
        if value is not None and value < minimum:
            parser.error(f'--{field} must be at least {minimum}')
    if getattr(args, 'summit_only', False) and not args.staged:
        parser.error('--summit-only requires --staged')
    args.func(args)


if __name__ == "__main__":
    main()
