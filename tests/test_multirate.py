"""Control-boundary timing and asynchronous planning on the 14-DOF environment."""

import math
import unittest

import torch

from envs.trajectory_tracking import TrajectoryTrackingEnv
from training.cli import parse_args
from training.environments import make_env


def setup_env(n=1, **kwargs):
    kwargs.setdefault("initial_state", [0, 0, 0, 15, 0, 0])
    env = TrajectoryTrackingEnv("sport_sedan_ev", n, "cpu", random_seed=23, **kwargs)
    env.reset()
    return env


def straight(n=1, speed=15., offset=0.):
    t = torch.arange(9) * .5
    return torch.stack((speed*t, 0*t + offset, 0*t, 0*t + speed), -1).repeat(n, 1, 1)


def advance(env, count=1):
    for _ in range(count):
        state = env.s.clone()
        state[:, :2] += state[:, 3:5] * env.dt
        env.step(env.u, override_s=state, auto_reset=False)


class MultiRateTests(unittest.TestCase):
    def test_plan_ticks_have_no_cumulative_rounding_error(self):
        env = setup_env(control_dt=.01, integration_dt=.004, replan_period=.075)
        ticks = []
        for i in range(31):
            if i:
                advance(env)
            env.obs()  # multiple readers of the same control state
            if env.planning_request().env_ids.numel():
                ticks.append(i)
        self.assertEqual(ticks, [0, 8, 15, 23, 30])
        self.assertEqual(env.plans.updates.item(), 4)
        self.assertAlmostEqual(env.sim_time_s.item(), .30)
        steps = torch.arange(0, 150001)
        self.assertTrue(torch.equal(env.clock.cycle(steps), steps * 2 // 15))
        self.assertEqual(env.current_obs.shape, (1, 130))

    def test_rk4_hits_control_boundary_and_holds_action(self):
        env = setup_env(control_dt=.01, integration_dt=.004)
        times = []

        def rhs(t, s):
            times.append(t.item())
            return torch.ones_like(s)

        env.dynamics = rhs
        result = env._integrate()
        torch.testing.assert_close(result, env.s + .01)
        self.assertEqual(len(times), 12)
        torch.testing.assert_close(torch.tensor(times[3::4]), torch.tensor([.004, .008, .01]))
        env.step(env.u)
        self.assertEqual(env.step_count.item(), 1)
        self.assertEqual(env.rollout_recorder.metadata["control_dt_s"], .01)

    def test_cli_and_legacy_timing(self):
        def from_cli(*args):
            _, cfg, _, _ = parse_args("ppo", ["train", "--device", "cpu", "--num-parallel", "2", *args])
            return make_env(cfg)

        env = from_cli("--control-dt", ".02", "--integration-dt", ".003", "--preview-dt", ".5",
                       "--replan-period", ".075")
        self.assertEqual((env.control_dt, env.integration_dt, env.replan_period, env.preview_dt),
                         (.02, .003, .075, .5))
        self.assertAlmostEqual(sum(env.integration_steps), .02)
        self.assertEqual(len(env.integration_steps), 7)
        legacy = from_cli("--dt", ".012", "--substeps", "3")
        self.assertEqual(legacy.integration_steps, (.004,) * 3)
        for kwargs in (dict(integration_dt=.02), dict(integration_dt=.003, rk4_substeps=2),
                       dict(replan_period=.009), dict(replan_period=5)):
            with self.assertRaises(ValueError):
                setup_env(**kwargs)

    def test_delayed_ego_output_uses_capture_pose_and_time(self):
        env = setup_env(initial_state=[4, 5, math.pi / 2, 0, 15, 0])
        env.update_reference(straight()[:, 1:])
        advance(env, 2)
        request = env.planning_request([0])
        advance(env, 3)
        env.update_reference(straight()[:, 1:], request=request)
        self.assertAlmostEqual(request.time_s.item(), .02)
        self.assertAlmostEqual(request.pose[0, 1].item(), 5.3, places=5)
        self.assertAlmostEqual(env.plans.delay.item(), .03)
        self.assertAlmostEqual(env.remaining_s.item(), 3.97, places=5)
        torch.testing.assert_close(env.preview[0, 0, :2], torch.tensor([7.5, 0.]), atol=1e-5, rtol=0)
        self.assertFalse(env.preview[0, -1].any())
        with self.assertRaisesRegex(ValueError, "Stale"):
            env.update_reference(straight()[:, 1:], request=request)

    def test_request_order_expiry_and_partial_reset(self):
        env = setup_env(2, replan_period=.02)
        points = straight(2)[:, 1:]
        env.update_reference(points, request=env.planning_request())
        advance(env, 2)
        old = env.planning_request()
        advance(env, 2)
        latest = env.planning_request()
        env.update_reference(points, request=latest)
        cache = env.plans.path.clone()
        with self.assertRaisesRegex(ValueError, "Stale"):
            env.update_reference(points, request=old)
        torch.testing.assert_close(env.plans.path, cache)
        advance(env, 2)
        pending = env.planning_request()
        env.is_done[0] = 1
        env.reset_done_envs()
        advance(env)
        self.assertEqual(env.step_count.tolist(), [1, 7])
        with self.assertRaisesRegex(ValueError, "previous-episode"):
            env.update_reference(points, request=pending)
        torch.testing.assert_close(env.plans.path[1], cache[1])
        short = env.planning_request([1])
        advance(env, 3)
        with self.assertRaisesRegex(ValueError, "expired"):
            env.update_reference(torch.tensor([[[.15, 0, 0, 15], [.3, 0, 0, 15]]]),
                                 times_s=[.01, .02], request=short)
        torch.testing.assert_close(env.plans.path[1], cache[1])

    def test_rolling_world_plans_across_heading_wrap(self):
        env = setup_env(initial_state=[0, 0, math.pi, -15, 0, 0], replan_period=.075)
        env.update_reference(straight()[:, 1:])
        t = torch.arange(10) * .5
        for step in range(1, 32):
            advance(env)
            request = env.planning_request()
            if not request.env_ids.numel():
                continue
            # The world-frame planner reports -pi while the car's heading is +pi.
            before = env.reference.clone()
            plan = torch.stack((request.pose[0, 0] - 15 * t, t*0 + .05, t*0 - math.pi, t*0 + 15), -1)
            env.update_reference(plan[None], frame="world", times_s=t, request=request)
            torch.testing.assert_close(env.reference, before, atol=2e-5, rtol=0)
            self.assertTrue(env.preview[..., 6].all())
            self.assertGreater(env.preview[..., 3].min().item(), .99)
        self.assertEqual(env.plans.updates.item(), 5)

    def test_switch_keeps_current_reference_and_control_history(self):
        env = setup_env(2, replan_period=.1)
        env.update_reference(straight(2)[:, 1:])
        advance(env, 10)
        before, past = env.reference.clone(), env.past.clone()
        env.update_reference(straight(2, offset=.1), times_s=torch.arange(9)*.5, request=env.planning_request())
        torch.testing.assert_close(env.reference, before)
        torch.testing.assert_close(env.past, past)
        self.assertTrue(0 < env.preview[0, 0, 1] < .1)
        self.assertGreater(env.preview[0, 0, 2].item(), 0)
        self.assertGreater(env.plans.path[0, :, 3].abs().max().item(), 0)
        self.assertAlmostEqual(env.preview[0, 3, 2].item(), 0, places=5)
        self.assertAlmostEqual(env.preview[0, 3, 1].item(), .1, places=5)
        advance(env, 10)
        cache = env.plans.path.clone()
        bad = straight(2)
        bad[1] = straight(speed=25)[0]
        with self.assertRaisesRegex(ValueError, "transition"):
            env.update_reference(bad[:, 1:], request=env.planning_request())
        torch.testing.assert_close(env.plans.path, cache)
