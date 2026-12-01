"""Terrain-aware crawl gait, tuned by CEM; not a hardware controller.

Uses the known simulation height map and analytic inverse kinematics. The
MuJoCo joints, servo gains, torque limits and robot mass remain unchanged.
"""
import math
import numpy as np


NAMES = ('speed_m_s', 'swing_seconds', 'body_height_m', 'clearance_m',
         'foot_spread', 'pitch_gain', 'body_lead_m', 'foreaft_bias_m',
         'rise_anticipation', 'hip_offset_rad', 'knee_offset_rad', 'swing_outward_m')
# With arm gait the two hands lead the cycle: they reach the highest treads
# first so the feet can follow onto verified support.
ARM_ORDER = (0, 3, 6, 7, 1, 4, 2, 5)
# Arms swing once per two foot cycles: they hold their grip twice as long,
# which keeps three or more supports loaded while the feet keep stepping.
ARM_SCHEDULE = (0, 3, 6, 1, 4, 7, 2, 5, 0, 3, 1, 4, 2, 5)
# Quadruped + two arm outriggers (18 servos): the four legs keep the proven
# diagonal order; arms interleave between leg pairs so lateral supports
# replant mid-cycle instead of swinging back-to-back at the cycle tail.
QUAD_ARM_ORDER = (0, 3, 4, 1, 5, 2)
MEAN = np.array([.045, .65, .32, .055, .95, 1., .045, .015, .7, .03, 0., .13])
SCALE = np.array([.02, .18, .04, .025, .12, .25, .02, .035, .2, .08, .1, .05])
LOW = np.array([.012, .25, .22, .025, .7, .35, .012, -.08, 0., -.12, -.18, 0.])
HIGH = np.array([.10, 1.2, .38, .14, 1.18, 1.4, .10, .10, 1., .20, .20, .23])


def smooth(x):
    x = max(0., min(1., x))
    return x*x*(3.-2.*x)


def inverse_kinematics(points, legs, hip_travel=.9, knee_travel=.8, upper_length=.175, lower_length=math.hypot(.147, -.263), horizontal_scale=1., joints_per_leg=3):
    """Feet in torso coordinates -> the CAD's yaw/hip/knee coordinates."""
    result = np.zeros(joints_per_leg*len(legs))
    lower_scale = lower_length/math.hypot(.147, .263)
    lx, lz = .147*lower_scale*horizontal_scale, -.263*lower_scale
    l1, l2 = math.hypot(upper_length*horizontal_scale, .041), math.hypot(lx, lz)
    phi1, phi2 = math.atan2(.041, upper_length*horizontal_scale), math.atan2(lz, lx)
    for i, leg in enumerate(legs):
        ax, ay, home, _ = leg[:4]
        anchor_z = leg[4] if len(leg) > 4 else .005
        leg_upper = leg[5] if len(leg) > 5 else upper_length
        leg_lower = leg[6] if len(leg) > 6 else lower_length
        local_lx, local_lz = .147*leg_lower/math.hypot(.147, .263)*horizontal_scale, -.263*leg_lower/math.hypot(.147, .263)
        local_l1 = math.hypot(leg_upper*horizontal_scale, .041)
        local_l2 = math.hypot(local_lx, local_lz)
        local_phi1, local_phi2 = math.atan2(.041, leg_upper*horizontal_scale), math.atan2(local_lz, local_lx)
        dx, dy = points[i, 0]-ax, points[i, 1]-ay
        yaw = (math.atan2(dy, dx)-home+math.pi) % (2*math.pi)-math.pi
        r, z = math.hypot(dx, dy)-.060*horizontal_scale, points[i, 2]-anchor_z
        cosine = (r*r+z*z-local_l1*local_l1-local_l2*local_l2)/(2*local_l1*local_l2)
        elbow = -math.acos(max(-1., min(1., cosine)))
        alpha = math.atan2(z, r)-math.atan2(local_l2*math.sin(elbow), local_l1+local_l2*math.cos(elbow))
        result[joints_per_leg*i:joints_per_leg*i+3] = (max(-.9, min(.9, yaw)),
                              max(-hip_travel, min(hip_travel, local_phi1-alpha)),
                              max(-knee_travel, min(knee_travel, local_phi2-local_phi1-elbow)))
    return result


def ankle_command(hip, knee, pitch, env):
    """Pitch servo keeps the foot flat: undo the leg fold, the desired body
    pitch (scaled by the searched gain) and add the searched bias."""
    return float(np.clip(-(hip+knee) - pitch*getattr(env, 'ankle_pitch_gain', 1.)
                          + getattr(env, 'ankle_bias', 0.), -.6, .6))


class TerrainGait:
    # Interleave the front, middle and rear pairs so every support group gets
    # a chance to advance before another group starts a second leap.
    ORDER = (0, 3, 1, 4, 2, 5)

    @staticmethod
    def order_for(leg_count):
        # Quadruped diagonal sequence: front-left, rear-right, front-right,
        # rear-left (legs 0,1 front pair; 2,3 rear pair).
        return (0, 3, 1, 2) if leg_count == 4 else TerrainGait.ORDER

    def order(self):
        if getattr(self.env, 'arm_gait', False):
            return ARM_ORDER
        if getattr(self.env, 'quad_arms', False):
            # 'A' swings both outrigger arms together once per leg cycle while
            # all four legs hold stance, so support never drops below four.
            return (0, 3, 1, 2, 'A') if getattr(self.env, 'arm_swing', False) else (0, 3, 1, 2)
        return self.order_for(self.env.leg_count)

    def __init__(self, env, params, legs):
        self.env, self.p, self.legs = env, params, legs
        self.feet = env.data.geom_xpos[env.gait_feet_ids].copy()
        self.home = self.feet[:, :2]-env.data.qpos[:2]
        self.home[:, 1] *= params[4]
        if env.summit_gait:
            self.home[[2, 3] if env.leg_count == 4 or getattr(env, 'quad_arms', False) else [2, 5], 0] *= env.rear_home_scale
        self.reference_x = float(env.data.qpos[0])
        self.reference_y = 0.
        self.reference_z = float(env.data.qpos[2])
        self.pitch = 0.
        self.slot = -1
        self.start = self.feet[0].copy()
        self.target = self.start.copy()
        self.last_t = 0.
        self.placed_levels = np.zeros(env.leg_count, dtype=int)
        self.active = None
        self.parked = False
        self.jacobian = np.zeros((3, env.model.nv))
        self.arm_swing_now = False
        self.gait_t = None
        self.hold = 0.
        self.holding = False
        if getattr(env, 'arm_swing', False) and getattr(env, 'quad_arms', False):
            hands = env.data.geom_xpos[env.hand_ids].copy()
            self.arm_home = hands.copy()
            self.arm_home[:, :2] -= env.data.qpos[:2]
            self.arm_feet = hands.copy()
            self.arm_start = hands.copy()
            self.arm_target = hands.copy()

    def height(self, x, y=0.):
        if x < 0 or abs(y) > 1.2:
            return -.02
        spacing = self.env.step_spacing
        end = (self.env.steps-1)*spacing + self.env.tread + self.env.landing
        if x >= end:
            return -.02
        index = min(self.env.steps-1, max(0, int(x/spacing)))
        local_x = x-index*spacing
        board_length = self.env.tread + (self.env.landing if index == self.env.steps-1 else 0.)
        if local_x >= board_length:
            return -.02
        return (index+1)*self.env.rise

    def control(self, t):
        p = self.p
        dt = max(.003, t-self.last_t)
        self.last_t = t
        if self.env.summit_gait:
            actual = self.env.data.geom_xpos[self.env.gait_feet_ids]
            top_edge = (self.env.steps-1)*self.env.step_spacing
            hands_ok = self.env.leg_count == 6 or sum(i >= 6 for i in self.env.top_supports()) == 2
            if not self.parked and np.min(actual[:, 0]) > top_edge+.05 and np.min(actual[:, 2]) > self.env.steps*self.env.rise+.015 and self.env.data.qpos[0] > top_edge+.15 and len(self.env.top_supports()) >= 6 and hands_ok and np.max(np.abs(actual[:, 2]-(self.env.steps*self.env.rise+.032))) < .012:
                self.parked = True
                self.feet = actual.copy()
                self.reference_x = float(self.env.data.qpos[0])
            if self.parked:
                self.active = None
                return self.pose_control(self.feet, dt)
        if t < 1.2:
            return self.pose_control(self.feet, dt)
        t -= 1.2
        self.holding = False
        if getattr(self.env, 'touchdown_gate', False):
            # Touchdown gate: a swing slot cannot end while its foot is still
            # airborne.  The completed swing dwells at its target (u stays
            # near 1 so the leg keeps pressing) until real contact or the
            # 0.75-slot cap, so the next limb never lifts an unsupported leg.
            if self.gait_t is None:
                self.gait_t = t
            order_now = self.order()
            prev_idx = int(self.gait_t/p[1])
            prev_active = order_now[prev_idx % len(order_now)]
            if (prev_active != 'A' and int((self.gait_t+dt)/p[1]) > prev_idx
                    and self.hold < .75*p[1]
                    and not self.env.foot_on_surface(prev_active)):
                self.hold += dt
                self.holding = True
                # Keep pressing the unlanded foot toward its committed
                # foothold during the hold instead of freezing it in
                # mid-air, where it could never make contact.
                hold_target = getattr(self, 'hold_target', None)
                if (self.env.contact_gait and hold_target is not None
                        and hold_target[0] == prev_active):
                    foot = self.feet[prev_active]
                    self.feet[prev_active] = foot + (hold_target[1]-foot)*min(1., 3.*dt)
            else:
                self.hold = 0.
                self.gait_t += dt
            t = self.gait_t
        # A short lead supplies stance motion without winding up against a riser.
        if not self.holding:
            self.reference_x = min(self.reference_x+p[0]*dt, float(self.env.data.qpos[0])+p[6])
        slot = int(t/p[1])
        order = self.order()
        active = order[slot % len(order)]
        arm_slot = active == 'A'
        self.arm_swing_now = arm_slot
        self.active = None if arm_slot else active
        if slot != self.slot:
            if self.slot >= 0:
                old_active = order[self.slot % len(order)]
                if old_active != 'A' and self.env.contact_gait:
                    self.feet[old_active] = self.env.data.geom_xpos[self.env.gait_feet_ids[old_active]].copy()
                    self.placed_levels[old_active] = self.env.top_supports().get(old_active, 0)
                    self.hold_target = (old_active, self.target.copy())
                elif old_active != 'A':
                    self.feet[old_active] = self.target.copy()
                    self.placed_levels[old_active] = max(0, round((self.target[2]-getattr(self.env, 'foot_clearance', .032))/self.env.rise))
            self.slot = slot
            if arm_slot:
                self.arm_start = self.env.data.geom_xpos[self.env.hand_ids].copy()
                margin = getattr(self.env, 'edge_margin', None)
                if margin is None:
                    margin = .065*self.env.tread/.30
                spacing = self.env.step_spacing
                lookahead = max(self.env.tread/2, .15)
                for k in range(len(self.arm_start)):
                    tx = self.reference_x+self.arm_home[k, 0]+p[0]*p[1]*3+p[7]
                    tx = min(tx, self.arm_start[k, 0]+spacing*self.env.step_levels)
                    if tx >= -lookahead:
                        level = min(self.env.steps-1, max(0, int((tx+lookahead)/spacing)))
                        if tx < level*spacing+margin:
                            tx = level*spacing+margin
                    old_level = max(0, round((self.arm_start[k, 2]-.032)/self.env.rise))
                    if self.height(tx) > (old_level+self.env.step_levels)*self.env.rise+1e-6:
                        tx = (old_level+self.env.step_levels)*spacing-margin
                    hy = self.arm_home[k, 1]
                    if getattr(self.env, 'foothold_plan', False) and self.height(tx, hy) > 0.:
                        lvl = min(self.env.steps-1, max(0, int(tx/spacing)))
                        edge = lvl*spacing
                        board = self.env.tread+(self.env.landing if lvl == self.env.steps-1 else 0.)
                        lo, hi = edge+margin, edge+board-margin
                        if lo < hi:
                            tx = min(max(tx, lo), hi)
                    self.arm_target[k] = (tx, hy,
                                          self.height(tx, hy)+getattr(self.env, 'foot_clearance', .032)
                                          -getattr(self.env, 'foot_press', 0.))
            else:
                if self.env.contact_gait:
                    self.feet[active] = self.env.data.geom_xpos[self.env.gait_feet_ids[active]].copy()
                self.start = self.feet[active].copy()
                home_x = self.home[active, 0]
                if self.env.slope_home:
                    home_x = math.cos(self.pitch)*home_x - math.sin(self.pitch)*p[2]
                target_x = self.reference_x+home_x+p[0]*p[1]*3+p[7]
                # Placement margins scale with tread: they were hand-tuned on a
                # 0.30 m tread (half-tread lookahead, 65 mm edge margin, one-tread step).
                tread = self.env.tread
                spacing = self.env.step_spacing
                # Hook feet override the margin: hanging the toe over the slab
                # edge is the whole point, so they may sit within 12 mm of it.
                margin = getattr(self.env, 'edge_margin', None)
                if margin is None:
                    margin = .065*tread/.30
                # Lookahead for level assignment must not shrink below the rear
                # leg's home offset (~0.13 m) or it keeps the hind feet on the ground.
                lookahead = max(tread/2, .15)
                target_x = min(target_x, self.start[0]+spacing*(1.5 if self.env.summit_gait else self.env.step_levels))
                if target_x >= -lookahead:
                    level = min(self.env.steps-1, max(0, int((target_x+lookahead)/spacing)))
                    edge = level*spacing
                    if target_x < edge+margin:
                        target_x = edge+margin
                # Keep each swing within the configured number of stair levels.
                old_level = max(0, round((self.start[2]-getattr(self.env, 'foot_clearance', .032))/self.env.rise))
                if self.env.contact_gait:
                    old_level = self.env.top_supports().get(active, max(0, math.floor((self.start[2]-.025)/self.env.rise)))
                if self.height(target_x) > (old_level+self.env.step_levels)*self.env.rise+1e-6:
                    target_x = (old_level+self.env.step_levels)*spacing-margin
                # Front feet wait for the middle pair; the middle pair waits for
                # the rear pair. This prevents front legs climbing out of reach
                # while the hind legs are still on the ground.
                if self.env.leg_count == 4 or getattr(self.env, 'quad_arms', False):
                    followers = (2, 3) if active in (0, 1) else (0, 1)
                else:
                    followers = (1, 4) if active in (0, 3, 6, 7) else (2, 5) if active in (1, 4) else (0, 3)
                allowed_level = (self.env.steps if not getattr(self.env, 'level_gate', True)
                                 else int(np.min(self.placed_levels[list(followers)])) + self.env.step_levels)
                if self.height(target_x) > allowed_level*self.env.rise+1e-6:
                    target_x = allowed_level*spacing-margin
                if self.env.summit_gait:
                    target_x = min(target_x, (self.env.steps-1)*spacing+self.env.tread+self.env.landing-margin)
                hind_feet = (2, 3) if self.env.leg_count == 4 or getattr(self.env, 'quad_arms', False) else (2, 5)
                if self.env.contact_gait and active in hind_feet:
                    # Hind feet follow only after front and middle pairs support the
                    # next configured level, avoiding an unsupported group leap.
                    contacts = self.env.top_supports()
                    front_middle = (0, 1) if self.env.leg_count == 4 or getattr(self.env, 'quad_arms', False) else (0, 1, 3, 4)
                    next_level = min(contacts.get(i, 0) for i in front_middle)
                    follow_trigger_x = (old_level + .45) * spacing
                    if next_level > old_level and self.env.data.qpos[self.env.base] >= follow_trigger_x:
                        # Follow one tread at a time. The group gate above can
                        # otherwise keep a rear leg on the first tread forever.
                        follow_level = min(next_level, old_level + 1)
                        target_x = max(target_x, follow_level*spacing + margin)
                        target_x = min(target_x, self.start[0] + spacing)
                if getattr(self.env, 'foothold_plan', False):
                    # Explicit foothold commit: a foot aiming at a tread is snapped
                    # fully inside the board's landing interval so it can never
                    # touch down in a gap, on an overhanging edge, or drag through
                    # the open-riser void below the slab.
                    self.env.foothold_checks = getattr(self.env, 'foothold_checks', 0) + 1
                    if self.height(target_x, self.home[active, 1]) > 0.:
                        self.env.foothold_tread = getattr(self.env, 'foothold_tread', 0) + 1
                        lvl = min(self.env.steps-1, max(0, int(target_x/spacing)))
                        edge = lvl*spacing
                        board = self.env.tread + (self.env.landing if lvl == self.env.steps-1 else 0.)
                        lo, hi = edge+margin, edge+board-margin
                        if lo < hi:
                            snapped = min(max(target_x, lo), hi)
                            if snapped != target_x:
                                self.env.foothold_snaps = getattr(self.env, 'foothold_snaps', 0) + 1
                                target_x = snapped
                self.target = np.array([target_x, self.home[active, 1],
                                        self.height(target_x, self.home[active, 1])
                                        + getattr(self.env, 'foot_clearance', .032)
                                        - getattr(self.env, 'foot_press', 0.)])
        u = (t/p[1]) % 1.
        if arm_slot:
            xy_progress = smooth((u-.28)/.44)
            peak = max(float(np.max(self.arm_start[:, 2])),
                       float(np.max(self.arm_target[:, 2])))+p[3]
            for k in range(len(self.arm_feet)):
                tip = self.arm_start[k].copy()
                tip[:2] = self.arm_start[k, :2]+xy_progress*(self.arm_target[k, :2]-self.arm_start[k, :2])
                if u < .3:
                    tip[2] = self.arm_start[k, 2]+smooth(u/.3)*(peak-self.arm_start[k, 2])
                elif u > .72:
                    tip[2] = peak+smooth((u-.72)/.28)*(self.arm_target[k, 2]-peak)
                else:
                    tip[2] = peak
                self.arm_feet[k] = tip
            if u > .97:
                self.arm_feet = self.arm_target.copy()
            return self.pose_control(self.feet, dt)
        foot = self.start.copy()
        xy_progress = smooth((u-.28)/.44)
        foot[:2] = self.start[:2]+xy_progress*(self.target[:2]-self.start[:2])
        # With these hip limits a high vertical lift at the home radius is
        # unreachable. Sweep outwards first, then retract over the tread.
        if self.target[2] > self.start[2]+.05:
            foot[1] += math.copysign(p[11]*(1.-xy_progress)*math.sin(math.pi*u), foot[1])
        peak = max(self.start[2], self.target[2])+p[3]
        if u < .3:
            foot[2] = self.start[2]+smooth(u/.3)*(peak-self.start[2])
        elif u > .72:
            foot[2] = peak+smooth((u-.72)/.28)*(self.target[2]-peak)
        else:
            foot[2] = peak
        self.feet[active] = foot
        # Anticipate the next support height, and pitch along the support plane.
        supports = self.feet.copy()
        supports[active, 2] = self.start[2]+p[8]*(self.target[2]-self.start[2])
        control = self.pose_control(supports, dt)
        # Save the fully placed foot when the next slot starts.
        if u > .97:
            self.feet[active] = self.target.copy()
        return control

    def pose_control(self, supports, dt):
        p = self.p
        if self.env.contact_gait:
            supports = supports.copy()
            actual = self.env.data.geom_xpos[self.env.gait_feet_ids]
            for leg in range(len(self.legs)):
                if leg != self.active:
                    supports[leg] = actual[leg]
        lower_heights = supports[:, 2]-.032
        lower_x = supports[:, 0]-np.mean(supports[:, 0])
        heights = lower_heights
        slope = float(lower_x @ (lower_heights-np.mean(lower_heights)) / max(1e-5, lower_x @ lower_x))
        desired_pitch = max(-getattr(self.env, 'pitch_limit', .72), min(.15, -math.atan(slope)*p[5]))
        desired_z = float(np.mean(heights))+p[2]
        # Keep the low stance legs within their link reach until they
        # have followed onto the next tread. This changes only the IK target.
        desired_z = min(desired_z, float(np.min(heights))+getattr(self.env, 'low_reach_cap', .40))
        blend = 1-math.exp(-dt/.3)
        self.reference_z += blend*(desired_z-self.reference_z)
        self.pitch += blend*(desired_pitch-self.pitch)
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        relative = (self.feet-np.array([self.reference_x, self.reference_y, self.reference_z])) @ rotation
        hip_limit, knee_limit = self.env.travel
        jpl = getattr(self.env, 'joints_per_leg', 3)
        control = inverse_kinematics(relative, self.legs, hip_limit, knee_limit, self.env.upper_length, self.env.lower_length, self.env.horizontal_scale, joints_per_leg=jpl)
        control[1::jpl] = np.clip(control[1::jpl]+p[9], -hip_limit, hip_limit)
        control[2::jpl] = np.clip(control[2::jpl]+p[10], -knee_limit, knee_limit)
        if jpl == 4:
            control[3::jpl] = [ankle_command(control[jpl*i+1], control[jpl*i+2], self.pitch, self.env)
                               for i in range(len(self.legs))]
        if self.env.contact_gait and self.active is not None:
            # Place the swinging foot in the measured torso frame. Using the
            # desired frame here can aim below a slab when the body lags pitch.
            import mujoco
            actual_rotation = np.empty(9)
            mujoco.mju_quat2Mat(actual_rotation, self.env.data.qpos[3:7])
            actual_relative = (self.feet-self.env.data.qpos[:3]) @ actual_rotation.reshape(3, 3)
            swing_control = inverse_kinematics(actual_relative, self.legs, hip_limit, knee_limit,
                                              self.env.upper_length, self.env.lower_length, self.env.horizontal_scale, joints_per_leg=jpl)
            i = self.active
            control[jpl*i:jpl*i+jpl] = swing_control[jpl*i:jpl*i+jpl]
            if jpl == 4:
                control[jpl*i+jpl-1] = ankle_command(control[jpl*i+1], control[jpl*i+2], self.pitch, self.env)
        # Compensate the load through the existing position servo's setpoint.
        # This supplies only joint effort, through the existing 6/15 Nm limits.
        import mujoco
        d, m = self.env.data, self.env.model
        stance = [i for i in range(len(self.legs)) if i != self.active]
        force = np.array([0., 0., float(m.body_mass.sum())*9.81/len(stance)])
        gain = getattr(self, 'balance_gain', 0.)
        positions = d.geom_xpos[self.env.gait_feet_ids[stance]]
        lever = positions[:, 0]-np.mean(positions[:, 0])
        current_rotation = np.empty(9)
        mujoco.mju_quat2Mat(current_rotation, d.qpos[3:7])
        current_pitch = math.asin(float(np.clip(-current_rotation[6], -1., 1.)))
        pitch_moment = gain*(35.*(self.pitch-current_pitch)-6.*d.qvel[4])
        for stance_index, i in enumerate(stance):
            applied_force = force.copy()
            if gain:
                applied_force[0] = gain*(100.*(self.reference_x-d.qpos[0])-15.*d.qvel[0])/len(stance)
                applied_force[2] += gain*(100.*(self.reference_z-d.qpos[2])-15.*d.qvel[2])/len(stance)
                applied_force[2] -= pitch_moment*lever[stance_index]/max(.01, float(lever@lever))
                applied_force[2] = max(0., applied_force[2])
            self.jacobian[:] = 0.
            mujoco.mj_jac(m, d, self.jacobian, None,
                          d.geom_xpos[self.env.gait_feet_ids[i]], int(m.geom_bodyid[self.env.gait_feet_ids[i]]))
            indices = self.env.qvel[jpl*i:jpl*i+jpl]
            torque = -self.jacobian[:, indices].T @ applied_force
            control[jpl*i:jpl*i+jpl] += torque/self.env.servo_kp
        limits = np.tile([.9, hip_limit, knee_limit] + ([.6] if jpl == 4 else []), len(self.legs))
        control = np.clip(control, -limits, limits)
        if getattr(self.env, 'arm_swing', False) and getattr(self.env, 'quad_arms', False):
            arm_legs = [self.env.legs[i] for i in self.env.arm_indices]
            arm_relative = (self.arm_feet-np.array([self.reference_x, self.reference_y, self.reference_z])) @ rotation
            arm_ctrl = inverse_kinematics(arm_relative, arm_legs, hip_limit, knee_limit,
                                          self.env.upper_length, self.env.lower_length,
                                          self.env.horizontal_scale, joints_per_leg=3)
            arm_lim = np.tile([.9, hip_limit, knee_limit], len(arm_legs))
            control = np.concatenate([control, np.clip(arm_ctrl, -arm_lim, arm_lim)])
        return control


STAGE_NAMES = NAMES + ('summit_height_delta_m', 'summit_pitch_gain_delta',
                       'summit_lead_delta_m', 'summit_hip_delta_rad',
                       'summit_knee_delta_rad', 'summit_rear_span_scale',
                       'summit_speed_scale', 'summit_foreaft_delta_m', 'summit_balance_shift_m', 'summit_reach_cap_delta_m', 'summit_hip_travel_rad', 'summit_knee_travel_rad', 'summit_outward_delta_m', 'summit_spread_scale', 'summit_balance_gain')
STAGE_DEFAULT = np.array([0., 0., 0., 0., 0., 1., 1., 0., 0., 0., .9, .8, 0., 1., 0.])
STAGE_MEAN = np.concatenate((MEAN, STAGE_DEFAULT))
STAGE_SCALE = np.concatenate((SCALE, [.04, .2, .025, .08, .08, .2, .3, .04, .035, .06, .20, .40, .08, .15, .5]))
STAGE_LOW = np.concatenate((LOW, [-.22, -.6, -.08, -.3, -.3, .2, .3, -.16, -.02, -.20, .9, .8, -.23, .5, 0.]))
STAGE_HIGH = np.concatenate((HIGH, [.18, .6, .10, .3, .3, 1.3, 2., .20, .12, .10, 1.6, 2.4, .1, 1.3, 3.]))


class StagedTerrainGait(TerrainGait):
    """Learn a separate posture for transferring the body onto the final tread."""
    def __init__(self, env, params, legs):
        super().__init__(env, params[:len(NAMES)], legs)
        self.parameters = params.copy()
        self.initial_home = self.home.copy()
        self.initial_reach_cap = env.low_reach_cap
        self.maximum_travel = env.travel
        self.stage_contact = env.contact_gait
        self.physical_time = 0.
        self.virtual_time = 0.
        self.phase_wait = 0.
        jpl = getattr(env, 'joints_per_leg', 3)
        self.travel_joints = [(env.model.joint(f"leg{i}_{name}_j").id, jpl*i+j, j-1) for i in range(env.leg_count) for j,name in ((1,"hip"),(2,"knee"))]

    def control(self, t):
        elapsed = max(0., t-self.physical_time)
        self.physical_time = t
        if self.env.contact_gait and self.slot >= 0 and self.active is not None:
            period = self.parameters[1]
            phase = ((self.virtual_time-1.2)/period) % 1.
            actual = self.env.data.geom_xpos[self.env.gait_feet_ids[self.active]]
            peak = max(self.start[2], self.target[2])+self.p[3]
            waiting = (.25 < phase < .30 and actual[2] < peak-.025
                       or .68 < phase < .72 and np.linalg.norm(actual[:2]-self.target[:2]) > .035
                       or phase > .96 and self.target[2] > .1 and self.active not in self.env.top_supports())
            self.phase_wait = self.phase_wait+elapsed if waiting else 0.
            # A failed attempt is retried from measured foot position rather
            # than advancing a fictitious planted foot to the next tread.
            if not waiting or self.phase_wait > 6.:
                self.virtual_time += elapsed
        else:
            self.virtual_time += elapsed
        t = self.virtual_time
        base = self.parameters[:len(NAMES)].copy()
        extra = self.parameters[len(NAMES):]
        # Blend only after the body approaches the second tread; the approach
        # policy remains independently tunable from the summit transfer.
        blend = smooth((float(self.env.data.qpos[0])-.10)/.18)
        # The real quad tips over from its very first swing: with four legs the
        # CoM sits exactly on the support-triangle diagonal, so the lateral
        # shift and stance load compensation must run during the approach too.
        balance_blend = 1. if getattr(self.env, 'real_quad', False) else blend
        base[2] = max(.16, base[2]+blend*extra[0])
        base[5] = max(.1, base[5]+blend*extra[1])
        base[6] = max(.005, base[6]+blend*extra[2])
        base[9] += blend*extra[3]
        base[10] += blend*extra[4]
        base[0] *= 1.+blend*(extra[6]-1.)
        base[7] += blend*extra[7]
        if t >= 1.2:
            order = self.order()
            active = order[int((t-1.2)/base[1]) % len(order)]
            if active != 'A':
                desired_y = -math.copysign(balance_blend*extra[8], self.initial_home[active, 1])
                self.reference_y += (1.-math.exp(-max(.003, t-self.last_t)/.2))*(desired_y-self.reference_y)
        self.env.travel = (min(self.maximum_travel[0], .9+blend*(extra[10]-.9)), min(self.maximum_travel[1], .8+blend*(extra[11]-.8)))
        for joint_id, actuator, index in self.travel_joints:
            limit = self.env.travel[index]
            self.env.model.jnt_range[joint_id] = [-limit, limit]
            self.env.model.actuator_ctrlrange[actuator] = [-limit, limit]
        # Dead-reckoning only works for the tall model: the real quad can never
        # reach x>.10 on assumed landings, so the contact-aware phase would
        # never engage and targets drift out of reach forever.
        self.env.contact_gait = self.stage_contact and (blend > .1 or getattr(self.env, 'real_quad', False))
        self.env.low_reach_cap = self.initial_reach_cap + blend*extra[9]
        base[11] = max(0., base[11]+blend*extra[12])
        base[4] *= 1.+blend*(extra[13]-1.)
        self.balance_gain = balance_blend*extra[14]
        self.p = base
        self.home = self.initial_home.copy()
        self.home[:, 1] *= 1.+blend*(extra[13]-1.)
        self.home[[2, 3] if self.env.leg_count == 4 or getattr(self.env, 'quad_arms', False) else [2, 5], 0] *= 1.+blend*(extra[5]-1.)
        return super().control(t)
