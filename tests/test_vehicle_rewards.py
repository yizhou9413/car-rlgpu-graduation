"""Deterministic reward checks using the real batched dynamics and state overrides."""

import unittest

import torch

from envs.fixed_circle_iwd import FixedCircleIWDEnv
from envs.moose import MooseIWDEnv
from envs.singlelane import SingleLaneChangeStabilityIWDEnv


LANES = (MooseIWDEnv, SingleLaneChangeStabilityIWDEnv)
TASKS = (*LANES, FixedCircleIWDEnv)


def make_env(task, n, **options):
    env = task("sport_sedan_ev", n, "cpu", random_seed=123, **options)
    env.reset()
    return env


class VehicleRewardTests(unittest.TestCase):
    def check_components(self, env, reward, info):
        parts = {key: value for key, value in info.items() if key.startswith("reward_")}
        self.assertTrue(parts)
        for value in parts.values():
            self.assertEqual(value.shape, (env.n,))
            self.assertEqual(value.dtype, env.dtype)
            self.assertTrue(torch.isfinite(value).all())
        torch.testing.assert_close(sum(parts.values()), reward)
        if env.is_14dof:
            columns, values = env.rollout_signals()["rewards"]
            self.assertEqual(columns, tuple(parts))
            torch.testing.assert_close(values.sum(1), reward)

    def test_lane_progress_uses_displacement_at_both_ends(self):
        for task in LANES:
            with self.subTest(task=task):
                x = task.road_end_x - task.finish_margin - 2.
                y = sum(shift for _, _, shift in task.transitions)
                start = [[0, 0, 0, 20, 0, 0]] + [[x, y, 0, 20, 0, 0]] * 5
                env = make_env(task, len(start), initial_state=start)
                states = [
                    [.2, 0, 0, 20, 0, 0], [x + .2, y, 0, 20, 0, 0],
                    [x, y, 0, 0, 0, 0], [x - .2, y, 0, -20, 0, 0],
                    [x + .2, y + 1., 0, 20, 0, 0], [x + .1, y, 0, 10, 0, 0],
                ]
                _, reward, done, info = env.step(torch.zeros_like(env.u), override_s=states)
                self.check_components(env, reward, info)
                self.assertFalse(done.any())
                self.assertAlmostEqual(reward[0].item(), reward[1].item(), places=4)
                self.assertTrue((reward[1] > reward[2:]).all())
                self.assertLessEqual(reward[2], 0)
                self.assertEqual(info["reward_tracking_progress"][2], 0)
                self.assertLess(info["reward_tracking_progress"][3], 0)
                self.assertEqual(info["reward_stability_tyre_utilization"][0], 0)

    def test_lane_stability_and_final_straight(self):
        for task in LANES:
            with self.subTest(task=task):
                env = make_env(task, 3)
                start = task.transitions[-1][1]
                finish = task.road_end_x - task.finish_margin
                env.s[:, 0] = torch.tensor([start, (start + finish) / 2, finish])
                env.s[:, 5] = .3
                env.u[:, 0] = .1
                for term in env.settling_rewards().values():
                    self.assertEqual(term[0], 0)
                    self.assertTrue(term[0] > term[1] > term[2])
                env.lltr[:, 0] = torch.tensor([0., -.6, .9])
                env.utilization[:, 0] = torch.tensor([0., .7, 1.])
                terms = env.stability_rewards()
                for key in ("load_transfer", "tyre_utilization"):
                    self.assertEqual(terms[key][0], 0)
                    self.assertEqual(terms[key][1], 0)
                    self.assertLess(terms[key][2], 0)

    def test_circle_prefers_moving_drift_and_consistent_yaw_rate(self):
        env = make_env(FixedCircleIWDEnv, 8)
        v = 1.5 * env.speed_scale
        r = v / env.radius
        states = [
            [0, 0, 1, v, 0, r], [0, 0, 0, 0, 0, 0], [0, 0, 0, v, 0, r],
            [0, 0, 1, v, 0, -r], [0, 0, 1, v / 5, 0, r / 5],
            [0, .4 * env.radius, 1, v, 0, r], [0, 0, 1, v / 10, 0, r / 10],
            [0, 0, 1, -v, 0, r],
        ]
        _, reward, done, info = env.step(torch.zeros_like(env.u), override_s=states)
        self.check_components(env, reward, info)
        self.assertTrue((reward[0] > reward[1:]).all())
        self.assertLessEqual(reward[1], 0)
        self.assertEqual(info["reward_drift_sideslip"][1], 0)
        self.assertEqual(info["reward_drift_sideslip"][6], 0)
        self.assertLessEqual(reward[6], 0)
        self.assertLess(info["reward_drift_yaw_rate"][3], 0)
        self.assertEqual(done[-1], 1)
        self.assertEqual(reward[-1], -env.failure_cost)

    def test_circle_reward_is_invariant_around_a_full_lap(self):
        env = make_env(FixedCircleIWDEnv, 65)
        angle = torch.linspace(0., 2 * torch.pi, env.n)
        radius, speed = env.radius, env.speed_scale
        states = torch.stack((
            radius * angle.sin(), radius * (1 - angle.cos()), angle - env.target_sideslip,
            speed * angle.cos(), speed * angle.sin(), torch.full_like(angle, speed / radius),
        ), dim=1)
        _, reward, done, info = env.step(torch.zeros_like(env.u), override_s=states)
        self.assertFalse(done.any())
        self.check_components(env, reward, info)
        torch.testing.assert_close(reward, reward[0].expand_as(reward))

    def test_control_costs_use_vehicle_limits(self):
        for task in TASKS:
            with self.subTest(task=task):
                costs = []
                for preset in ("xcar", "loaded_van_ev"):
                    env = task(preset, 1, "cpu")
                    env.reset()
                    action = .5 * env.action_scale[None, :]
                    action[:, 0] = 0.
                    _, reward, _, info = env.step(action, override_s=env.s)
                    self.check_components(env, reward, info)
                    costs.append(torch.cat([v for k, v in info.items() if k.startswith("reward_control_")]))
                self.assertLess(costs[0].sum(), 0.)
                torch.testing.assert_close(*costs)

    def test_success_failure_and_timeout_are_exclusive(self):
        for task in TASKS:
            with self.subTest(task=task):
                env = make_env(task, 3, train=True, dtype=torch.float64)
                states = env.s.clone()
                states[0, 0] = float("nan")
                env.step_count[:2] = env.max_steps - 1
                if task in LANES:
                    states[2, 0] = task.road_end_x - task.finish_margin
                    states[2, 1] = sum(shift for _, _, shift in task.transitions)
                obs, reward, done, info = env.step(torch.zeros_like(env.u), override_s=states)
                self.check_components(env, reward, info)
                self.assertTrue(torch.isfinite(obs).all())
                self.assertEqual(done[0], 1)
                self.assertEqual(reward[0], -env.failure_cost)
                self.assertEqual(info["time_outs"].tolist(), [False, True, False])
                self.assertEqual(info["reward_terminal_failure"][1], 0)
                if task in LANES:
                    self.assertEqual(info["success"].tolist(), [False, False, True])
                    self.assertEqual(info["reward_terminal_success"].tolist(), [0., 0., env.success_bonus])

    def test_partial_reset_keeps_only_continuing_action_history(self):
        for task in TASKS:
            with self.subTest(task=task):
                env = make_env(task, 2, train=True)
                action = torch.zeros_like(env.u)
                action[:, 1:] = .5 * env.action_scale[1:]
                states = env.s.clone()
                states[0, 1] = 100.
                _, _, done, _ = env.step(action, override_s=states)
                self.assertEqual(done.tolist(), [1, 0])
                env.reset_done_envs()
                _, reward, _, info = env.step(env.u.clone(), override_s=env.s.clone(), auto_reset=False)
                self.check_components(env, reward, info)
                for key in ("torque_change", "suspension_change"):
                    self.assertFalse(info[f"reward_control_{key}"].any())
                self.assertLess(info["reward_control_torque_effort"][1], 0)
                if task in LANES:
                    self.assertFalse(info["reward_tracking_progress"].any())

    def test_planar_circle_has_no_suspension_or_torque_terms(self):
        env = FixedCircleIWDEnv("xcar", 2, "cpu", vehicle_model="planar", train=True)
        env.reset()
        _, reward, _, info = env.step(torch.tensor([[0., 1., 1.]] * 2))
        self.check_components(env, reward, info)
        self.assertIn("reward_control_wheel_speed_change", info)
        self.assertNotIn("reward_control_suspension_change", info)
        self.assertNotIn("reward_control_torque_change", info)
