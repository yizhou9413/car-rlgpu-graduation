"""Exercise the browser's snapshot contract using the real training proxy."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from training.cli import parse_args
from training.environments import make_env
from workbench.telemetry import ObservedEnvironment


class WorkbenchTests(unittest.TestCase):
    def observe(self, task, directory):
        _, args, config, _ = parse_args("ppo", [
            "train", task, "--device", "cpu", "--num-parallel", "2",
            "--workbench", "--workbench-period", "0.000001",
        ])
        env = ObservedEnvironment(make_env(args), args, config, Path(directory))
        env.reset()
        return env

    def test_published_rewards_match_applied_transition(self):
        for task in ("moose", "singlelane", "fixed_circle_iwd", "trajectory_tracking"):
            with self.subTest(task=task), TemporaryDirectory() as directory:
                env = self.observe(task, directory)
                try:
                    _, reward, _, info = env.step(torch.zeros_like(env.u))
                finally:
                    env.close("finished")
                metadata = json.loads((env.directory / "run.json").read_text())
                snapshot = json.loads((env.directory / "snapshot.json").read_text())
                names = metadata["groups"]["rewards"]["columns"]
                self.assertEqual(list(names), [key for key in info if key.startswith("reward_")])
                self.assertEqual(snapshot["status"], "finished")
                if task == "trajectory_tracking":
                    self.assertNotIn("success_rate", metadata["metrics"])
                    for row in snapshot["envs"]:
                        self.assertEqual(row["route"], env.plans.path[row["id"], :, :2].flatten().tolist())
                        self.assertEqual(len(row["tracking"]), len(env.tracking_columns))
                        self.assertEqual(row["preview"], env.preview[row["id"]].flatten().tolist())
                        self.assertEqual(metadata["scene"]["preview_times_s"], env.preview_times)
                for row in snapshot["envs"]:
                    self.assertAlmostEqual(sum(row["rewards"]), reward[row["id"]].item(), places=5)
                    self.assertEqual(row["trail"], [row["state"][:2]])

    def test_trails_are_bounded_and_do_not_cross_resets(self):
        with TemporaryDirectory() as directory:
            env = self.observe("moose", directory)
            try:
                action = torch.zeros_like(env.u)
                for _ in range(33):
                    env.step(action, override_s=env.s)
                states = env.s.clone()
                states[0, 1] = 5.
                env.step(action, override_s=states)
                terminal = env.last_frame
                env.reset_done_envs()
                env.step(action, override_s=env.s)
                self.assertEqual(terminal["envs"][0]["outcome"], 1)
                self.assertEqual([len(row["trail"]) for row in terminal["envs"]], [32, 32])
                self.assertEqual([len(row["trail"]) for row in env.last_frame["envs"]], [1, 32])
            finally:
                env.close("finished")
