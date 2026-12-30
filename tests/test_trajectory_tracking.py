"""Checks on the same batched path and actuator API used by RARL."""

import math
import unittest

import torch

from envs.reference_trajectory import rotate
from envs.trajectory_tracking import TrajectoryTrackingEnv
from training.cli import parse_args
from training.environments import make_env


def environment(n=4, **options):
    env = TrajectoryTrackingEnv("sport_sedan_ev", n, "cpu", random_seed=73, **options)
    env.reset()
    return env


def straight(n, speed=15., count=21):
    plan = torch.zeros(n, count, 3)
    plan[:, :, 0] = torch.arange(count)
    plan[:, :, 2] = speed
    return plan


class TrackingTests(unittest.TestCase):
    def test_reference_envelope_and_seed(self):
        env = environment(128, train=True, randomize_param={"D": (.50, .94)})
        path = env.plans.path
        again = environment(128, train=True, randomize_param={"D": (.50, .94)})
        torch.testing.assert_close(again.plans.path, path)
        self.assertGreater(path[:, 0, 4].std(), 2.)
        self.assertGreater(path[:, 30, 1].std(), .5)
        self.assertGreater(path[..., 3].max(), .005)
        self.assertLess(path[..., 3].min(), -.005)
        ay, ax = env.plans.limits(slice(None))
        for _ in range(5):
            self.assertTrue((path[..., 4].square() * path[..., 3].abs() <= ay + 1e-5).all())
            self.assertTrue((path[..., 4].square().diff(dim=1).abs() <= 2 * ax + 1e-4).all())
            self.assertTrue((path[..., 3].abs() <= env.plans.steer_bound).all())
            # Differencing world coordinates accumulates rounding at the scale of the map.
            tol = 2 * torch.finfo(path.dtype).eps * path[..., :2].abs().max().item()
            spacing = path[..., :2].diff(dim=1).norm(dim=-1)
            torch.testing.assert_close(spacing, torch.ones_like(spacing), atol=tol, rtol=0)
            env.plans.refresh(path.new_full((128, 1), 21), env.plans.issued + env.replan_steps)

    def test_refresh_clock_and_continuity(self):
        env = environment(3, replan_period=.05)
        before = env.plans.path.clone()
        state = env.s.clone()
        state[0, :3] = before[0, 21, :3]
        env.step_count[1] = 1
        for _ in range(4):
            env.step(env.u, override_s=state)
        self.assertEqual(env.plans.updates.tolist(), [0, 1, 0])
        env.step(env.u, override_s=state)
        torch.testing.assert_close(env.plans.path[0, :13], before[0, 19:32])
        self.assertFalse(torch.equal(env.plans.path[0, 20:], before[0, 20:]))
        self.assertEqual(env.plans.updates.tolist(), [1, 1, 1])
        self.assertEqual(env.step_count.tolist(), [5, 6, 5])
        self.assertTrue((env.preview[..., -1] == 1).all())
        torch.testing.assert_close(env.reference[0], before[0, 21])

    def test_future_time_grid_and_history(self):
        env = environment(2, initial_state=[0, 0, 0, 20, 0, 0])
        plan = torch.zeros(2, 8, 4)
        plan[..., 0] = torch.arange(1, 9) * 10
        plan[..., 3] = 20
        obs = env.update_reference(plan)
        self.assertEqual(obs.shape, (2, 130))
        torch.testing.assert_close(env.preview[..., 0], plan[..., 0])
        self.assertFalse(env.past.any())
        for i in range(1, 32):
            state = env.s.clone()
            state[:, 0] = .1 * i  # actual speed along X is half of plan speed
            action = env.u.clone()
            action[:, 1] = i
            env.step(action, override_s=state)
        self.assertAlmostEqual(env.preview[0, 0, 0].item(), 13.1, places=4)
        self.assertFalse(env.preview[:, -1].any())
        torch.testing.assert_close(env.past[0, :, 0], torch.tensor([-1., -3.]))
        torch.testing.assert_close(env.past[0, :, 9], torch.tensor([21., 1.]))
        past = env.past.clone()
        env.update_reference(plan[:1], [1])
        torch.testing.assert_close(past, env.past)
        self.assertEqual(env.plans.issued.tolist(), [0, 31])
        self.assertTrue(env.preview[1, -1, -1])
        env.is_done[0] = 1
        env.reset_done_envs()
        self.assertFalse(env.past[0].any())
        torch.testing.assert_close(past[1], env.past[1])
        self.assertTrue(env.plans.external[1])

    def test_time_interpolation_and_expiration(self):
        env = environment(1, initial_state=[0, 0, 0, 10, 0, 0], preview_horizon=2, preview_dt=.25)
        t = torch.tensor([0., .4, 1.])
        plan = torch.stack((10*t + .5*t.square(), t*0, t*0, 10 + t), -1)[None]
        env.update_reference(plan, times_s=t)
        offsets = env.offsets[:4]
        torch.testing.assert_close(env.preview[0, :4, 0], 10*offsets + .5*offsets.square())
        torch.testing.assert_close(env.preview[0, :4, 5], 10 + offsets)
        self.assertFalse(env.preview[0, 4:].any())
        env.step_count.fill_(99)
        _, _, done, info = env.step(env.u, override_s=env.s)
        self.assertEqual(done.item(), 2)
        self.assertTrue(info["reference_exhausted"].item())
        self.assertTrue(info["time_outs"].item())

    def test_spatial_reference_has_no_clock_deadline(self):
        env = environment(1, initial_state=[0, 0, 0, 15, 0, 0])
        env.update_reference(straight(1))
        env.step_count.fill_(200)
        env.step(env.u, override_s=env.s)
        self.assertFalse(env.exhausted.item())
        self.assertAlmostEqual(env.preview[0, 0, 0].item(), 7.5, places=5)

    def test_timed_curve_in_world_coordinates_and_atomic_rejection(self):
        env = environment(2, initial_state=[0, 0, math.pi, -10, 0, 0], dtype=torch.float64)
        a = env.offsets * .2
        zeros = torch.zeros_like(a)
        plan = torch.stack((50*a.sin(), 50*(1-a.cos()), a, zeros+10), -1).repeat(2, 1, 1)
        obs = env.update_reference(plan)
        torch.testing.assert_close(env.preview[0, :, 2], a.sin())
        world = plan.clone()
        world[..., :2] *= -1
        world[..., 2] -= math.pi
        torch.testing.assert_close(env.update_reference(world, frame="world"), obs)
        # Halfway through a 5 m circular segment the interpolant should follow
        # the arc (a single chord would cut inward by over 6 cm).
        midpoint = env.plans.path[0, 4, :2]
        self.assertAlmostEqual((midpoint - midpoint.new_tensor([0., -50.])).norm().item(), 50., places=4)
        saved = env.plans.path.clone()
        bad = plan.clone()
        bad[1, 3, 2] += .8
        for values, times in [(bad, None), (plan, a), (plan, a.flip(0)), (plan, zeros)]:
            with self.assertRaises(ValueError):
                env.update_reference(values, times_s=times)
            torch.testing.assert_close(env.plans.path, saved)

    def test_cli_resolves_sampling_grid(self):
        _, args, _, _ = parse_args("ppo", ["train", "--device", "cpu", "--num-parallel", "2",
                                          "--preview-horizon", "3", "--preview-points", "6"])
        env = make_env(args)
        self.assertEqual(env.reset().shape, (2, 116))
        self.assertEqual(env.preview_times, [.5, 1., 1.5, 2., 2.5, 3.])
        with self.assertRaises(ValueError):
            environment(preview_points=6, preview_horizon=3, preview_dt=.25)

    def test_pose_invariance_and_angle_wrap(self):
        env = environment(2, initial_state=[[0, 0, 0, 15, 0, 0], [21, -6, math.pi, -15, 0, 0]],
                          dtype=torch.float64)
        plan = straight(2).double()
        plan[:, :, 1] = .003 * plan[:, :, 0].square() - .2
        obs = env.update_reference(plan)
        self.assertEqual(obs.shape, (2, 130))
        torch.testing.assert_close(obs[0], obs[1])
        self.assertTrue((env.heading_error.abs() < .01).all())
        world = plan.clone()
        world[..., :2] = rotate(plan[..., :2], env.s[:, 2:3]) + env.s[:, None, :2]
        torch.testing.assert_close(env.update_reference(world, frame="world"), obs)
        _, reward, _, _ = env.step(env.u)
        torch.testing.assert_close(reward[0], reward[1])

    def test_partial_update_is_atomic_and_does_not_move_vehicle(self):
        env = environment(train=True)
        env.step(env.u)
        before = [t.clone() for t in (env.s, env.u, env.step_count, env.current_obs, env.plans.path)]
        points = straight(2)
        points[0, :, 1] = .5
        new = env.update_reference(points, [3, 1])
        for old, current in zip(before, (env.s, env.u, env.step_count)):
            torch.testing.assert_close(old, current)
        torch.testing.assert_close(before[3][[0, 2]], new[[0, 2]])
        torch.testing.assert_close(before[4][[0, 2]], env.plans.path[[0, 2]])
        self.assertAlmostEqual(env.lateral[3].item(), -.5, places=5)
        self.assertEqual(env.preview[3, :, -1].tolist(), [1., 1., 0., 0., 0., 0., 0., 0.])
        self.assertEqual(env.preview[3, -1].abs().sum(), 0.)
        saved = env.plans.path.clone()
        for column, value in ((0, 8.), (1, 4.), (2, 29.), (2, float("nan"))):
            bad = points.clone()
            bad[1, 7, column] = value
            with self.assertRaises(ValueError):
                env.update_reference(bad, [1, 3])
            torch.testing.assert_close(saved, env.plans.path)
        with self.assertRaises(ValueError):
            env.update_reference(points, [1, 1])
        env.step(env.u)
        torch.testing.assert_close(saved, env.plans.path)

    def test_exhaustion_timeout_failure_and_partial_reset(self):
        env = environment(initial_state=[0, 0, 0, 15, 0, 0])
        env.update_reference(straight(4))
        state = env.s.clone()
        state[0, 0] = 21
        state[1, 1] = 4
        env.step_count[1:3] = env.max_steps - 1
        state[3, 0] = .15
        obs, reward, done, info = env.step(env.u, override_s=state)
        self.assertEqual(done.bool().tolist(), [True, True, True, False])
        self.assertEqual(info["time_outs"].tolist(), [True, False, True, False])
        self.assertEqual(info["reference_exhausted"].tolist(), [True, False, False, False])
        self.assertEqual(reward[1], -40.)
        torch.testing.assert_close(sum(v for k, v in info.items() if k.startswith("reward_")), reward)
        reset = env.reset_done_envs()
        torch.testing.assert_close(reset[3], obs[3])
        self.assertEqual(env.step_count.tolist(), [0, 0, 0, 1])
        self.assertEqual(env.plans.external.tolist(), [False, False, False, True])
        self.assertEqual(done.bool().tolist(), [True, True, True, False])

    def test_costs_use_applied_actuators_and_physical_work(self):
        env = environment(5, initial_state=[0, 0, 0, 15, 0, 0])
        env.update_reference(straight(5))
        state = env.s.clone()
        state[:, 0] = .15
        state[1, 1] = 1.
        state[2, 7] = .2
        state[4, 16] = .25
        action = env.u.clone()
        action[3, 1] = -100
        action[4, 5] = 200
        _, reward, _, info = env.step(action, override_s=state)
        self.assertTrue((reward[0] > reward[1:]).all())
        self.assertLess(info["reward_tracking_lateral"][1], 0)
        self.assertLess(info["reward_ride_roll"][2], 0)
        drive, suspension = env.actuator_work()
        torch.testing.assert_close(drive[3], state[3, 20] * 100 * env.dt)
        self.assertEqual(suspension[4], .5)
        self.assertLess(info["reward_energy_drive"][3], 0)
        self.assertLess(info["reward_energy_suspension"][4], 0)

    def test_rarl_strength_survives_replan_and_other_rows_reset(self):
        _, args, config, _ = parse_args("rarl", ["train", "--device", "cpu", "--num-parallel", "32"])
        clean = make_env(args)
        clean.reset()
        env = make_env(args)
        self.assertIsInstance(env, TrajectoryTrackingEnv)
        env.configure_adversary("abc", config["adversary"])
        env.reset()
        torch.testing.assert_close(clean.plans.path, env.plans.path)
        k = env.adversary.strength.clone()
        self.assertGreater(k.std(), .1)
        self.assertTrue(((k >= 0) & (k <= 1)).all())
        env.update_reference(straight(1), [1])
        env.step_count[0] = env.max_steps - 1
        env.step(env.u, adversary_action=torch.ones_like(env.adversary.raw))
        physical = env.adversary.physical.clone()
        self.assertGreater(physical.abs().sum(), 0)
        env.reset_done_envs()
        self.assertFalse(env.adversary.physical[0].any())
        torch.testing.assert_close(physical[1:], env.adversary.physical[1:])
        torch.testing.assert_close(k[1:], env.adversary.strength[1:])
        self.assertNotEqual(k[0], env.adversary.strength[0])
