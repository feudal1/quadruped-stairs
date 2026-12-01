"""Physics regressions for morphology and the staged stair controller."""
import unittest
import json
from pathlib import Path
import mujoco
import numpy as np
from train_stairs import StairEnv, LOWER
from terrain_gait import (inverse_kinematics, TerrainGait, StagedTerrainGait,
                          MEAN, STAGE_DEFAULT)


class StairModelTests(unittest.TestCase):
    def test_stored_baseline_and_stage_reset_reproduce(self):
        policy = json.loads((Path(__file__).parent/'results/250mm-open-180mm-policy-20261104.json').read_text())
        params = np.array(policy['parameters'])
        env = StairEnv(.18, .25, 3, 50, landing=.6, low_reach_cap=.5,
                       pitch_limit=1.05, open_risers=True)
        _, ordinary = env.rollout(params, True)
        self.assertAlmostEqual(ordinary['progress_m'], .705, places=3)
        self.assertEqual(ordinary['max_supported_step'], 2)
        staged = np.concatenate((params, STAGE_DEFAULT))
        _, first = env.rollout(staged, True)
        _, second = env.rollout(staged, True)
        self.assertEqual(first, second)
        self.assertEqual(ordinary, first)
        env.close()

    def test_inverse_kinematics_matches_compiled_morphologies(self):
        for horizontal, upper, lower in ((1., .175, LOWER), (.6, .175, LOWER),
                                          (.7, .19, .32), (.8, .22, .38)):
            with self.subTest(horizontal=horizontal, upper=upper, lower=lower):
                env = StairEnv(.18, .25, 3, 1, horizontal_scale=horizontal,
                               upper_length=upper, lower_length=lower,
                               travel=(1.1, 1.05))
                env.data.qpos[:3] = 0
                env.data.qpos[3:7] = [1, 0, 0, 0]
                for pose in ([.1, -.2, .2], [-.1, .15, -.15], [0, 0, 0]):
                    env.data.qpos[env.qpos] = np.tile(pose, 6)
                    mujoco.mj_forward(env.model, env.data)
                    solved = inverse_kinematics(
                        env.data.geom_xpos[env.foot_ids], env.legs,
                        1.1, 1.05, upper, lower, horizontal)
                    np.testing.assert_allclose(solved, np.tile(pose, 6), atol=3e-4)
                env.close()

    def test_compact_scale_preserves_lateral_leg_spread(self):
        full = StairEnv(.18, .25, 3, 1, horizontal_scale=1.)
        compact = StairEnv(.18, .25, 3, 1, horizontal_scale=.6)
        try:
            for i in range(6):
                self.assertAlmostEqual(compact.legs[i][0], full.legs[i][0]*.6, places=6)
                self.assertAlmostEqual(compact.legs[i][1], full.legs[i][1], places=6)
                body = compact.model.body(f'leg{i}_yaw')
                self.assertAlmostEqual(body.pos[1], full.model.body(f'leg{i}_yaw').pos[1], places=6)
        finally:
            full.close()
            compact.close()

    def test_robot_layout_has_six_feet_and_two_separate_hands(self):
        env = StairEnv(.18, .25, 3, 1, leg_count=8, open_risers=True,
                       upper_length=.22, lower_length=.42, horizontal_scale=.85)
        try:
            self.assertEqual(len(env.leg_config), 8)
            self.assertEqual(sum(leg[4] == 0 for leg in env.leg_config), 6)
            self.assertEqual(sum(leg[4] > 0 for leg in env.leg_config), 2)
            self.assertTrue(all(env.model.geom(f'foot{i}') for i in range(6)))
            self.assertTrue(all(env.model.geom(f'hand{i}') for i in (6, 7)))
            self.assertAlmostEqual(env.leg_config[6][1], -env.leg_config[7][1], places=6)
            self.assertAlmostEqual(env.leg_config[6][4], env.leg_config[7][4], places=6)
            self.assertEqual(env.model.nu, 24)
            env.data.qpos[:3] = [-.45, 0, env.initial_body_z]
            env.data.qpos[3:7] = [1, 0, 0, 0]
            mujoco.mj_forward(env.model, env.data)
            feet = env.data.geom_xpos[env.foot_ids]
            hands = env.data.geom_xpos[env.hand_ids]
            self.assertEqual(len(feet), 6)
            self.assertEqual(len(hands), 2)
            self.assertGreater(float(np.min(feet[:, 2]-.032)), -.02)
            self.assertGreater(float(np.min(hands[:, 2]-.038)), -.08)
            self.assertLess(float(np.max(feet[:, 0])-np.min(feet[:, 0])), .75)
        finally:
            env.close()

    def test_arm_lengths_are_independent_ik_and_model_parameters(self):
        env = StairEnv(.18, .25, 3, 1, leg_count=8)
        try:
            original = env.legs[6][5:7]
            self.assertEqual(original, (.22, .42))
            self.assertNotEqual(env.legs[0][5:7], env.legs[6][5:7])
            original_hand = env.model.geom_pos[env.model.geom('hand6').id].copy()
            env.set_morphology(arm_upper_length=.30, arm_lower_length=.50)
            self.assertEqual(env.legs[6][5:7], (.30, .50))
            self.assertNotEqual(env.model.geom_pos[env.model.geom('hand6').id, 0], original_hand[0])
        finally:
            env.close()

    def test_morphology_and_counterweight_controls_are_applied(self):
        env = StairEnv(.18, .25, 3, 1, leg_count=8, counterweight_mass=.5)
        try:
            body_id = env.model.body('leg6_yaw').id
            original = env.model.body_pos[body_id].copy()
            env.set_morphology(upper_leg_z=.11, upper_leg_x=.16, counterweight_x=.12)
            self.assertAlmostEqual(env.model.body_pos[body_id][0], .16)
            self.assertAlmostEqual(env.leg_config[6][4], .11)
            self.assertFalse(np.allclose(env.model.body_pos[body_id], original))
            env.rollout(np.concatenate((MEAN, STAGE_DEFAULT)), terrain=True)
            self.assertAlmostEqual(env.data.qpos[env.counterweight_qpos], .12, places=2)
        finally:
            env.close()

    def test_stair_height_map_marks_tread_gap_as_unsupported(self):
        env = StairEnv(.18, .25, 3, 1, open_risers=True, tread_gap=.02)
        try:
            self.assertAlmostEqual(env.step_spacing, .20)
            gait = TerrainGait(env, MEAN.copy(), env.legs)
            self.assertAlmostEqual(gait.height(.17), .25)
            self.assertAlmostEqual(gait.height(.19), -.02)
            self.assertAlmostEqual(gait.height(.21), .50)
            self.assertAlmostEqual(gait.height(.39), -.02)
        finally:
            env.close()

    def test_zero_stage_deltas_preserve_approach_commands(self):
        env = StairEnv(.18, .25, 3, 1)
        env.data.qpos[:3] = [-.45, 0, .245]
        env.data.qpos[3:7] = [1, 0, 0, 0]
        mujoco.mj_forward(env.model, env.data)
        ordinary = TerrainGait(env, MEAN.copy(), env.legs)
        staged = StagedTerrainGait(env, np.concatenate((MEAN, STAGE_DEFAULT)), env.legs)
        for time in np.arange(0., 4., .015):
            np.testing.assert_allclose(ordinary.control(time), staged.control(time), atol=1e-12)
        env.close()

    def test_failed_landing_does_not_increment_contact_level(self):
        env = StairEnv(.18, .25, 3, 1, contact_gait=True)
        env.data.qpos[:3] = [-.45, 0, .245]
        env.data.qpos[3:7] = [1, 0, 0, 0]
        mujoco.mj_forward(env.model, env.data)
        gait = TerrainGait(env, MEAN.copy(), env.legs)
        gait.control(1.21)
        # A desired point on a board is not evidence of an actual landing.
        gait.target[:] = [.10, -.25, .282]
        gait.control(1.21 + MEAN[1])
        self.assertEqual(gait.placed_levels[0], 0)
        env.close()

    def test_hind_leg_moves_to_next_tread_during_synchronous_multi_level_gait(self):
        env = StairEnv(.18, .25, 11, 1, landing=.6, contact_gait=True,
                       step_levels=3, simultaneous_levels=True)
        try:
            env.data.qpos[:3] = [.32, 0, .75]
            env.data.qpos[3:7] = [1, 0, 0, 0]
            mujoco.mj_forward(env.model, env.data)
            env.top_supports = lambda: {0: 3, 1: 3, 2: 1, 3: 3, 4: 3, 5: 1}
            env.data.geom_xpos[env.foot_ids[2]] = [.04, -.45, .282]
            gait = TerrainGait(env, MEAN.copy(), env.legs)
            gait.home[2, 0] = -.58
            gait.slot = 3
            gait.pose_control = lambda supports, dt: np.zeros(18)
            gait.control(1.2 + 4*MEAN[1] + .01)
            self.assertGreaterEqual(gait.target[0], .18 + .039)
            self.assertEqual(gait.height(gait.target[0]), .50)
        finally:
            env.close()

    def test_hind_leg_waits_until_body_advances_before_following(self):
        env = StairEnv(.18, .25, 11, 1, landing=.6, contact_gait=True,
                       step_levels=3, simultaneous_levels=True)
        try:
            env.data.qpos[:3] = [.20, 0, .75]
            env.data.qpos[3:7] = [1, 0, 0, 0]
            mujoco.mj_forward(env.model, env.data)
            env.top_supports = lambda: {0: 3, 1: 3, 2: 1, 3: 3, 4: 3, 5: 1}
            env.data.geom_xpos[env.foot_ids[2]] = [.04, -.45, .282]
            gait = TerrainGait(env, MEAN.copy(), env.legs)
            gait.home[2, 0] = -.48
            gait.slot = 3
            gait.pose_control = lambda supports, dt: np.zeros(18)
            gait.control(1.2 + 4*MEAN[1] + .01)
            self.assertAlmostEqual(gait.height(gait.target[0]), .25)
        finally:
            env.close()

    def test_long_model_initial_feet_do_not_penetrate_ground(self):
        env = StairEnv(.18, .25, 3, .1, upper_length=.26, lower_length=.45)
        env.data.qpos[:3] = [-.45, 0, env.initial_body_z]
        env.data.qpos[3:7] = [1, 0, 0, 0]
        mujoco.mj_forward(env.model, env.data)
        self.assertGreater(np.min(env.data.geom_xpos[env.foot_ids, 2])-.032, -.02)
        env.close()


if __name__ == '__main__':
    unittest.main()
