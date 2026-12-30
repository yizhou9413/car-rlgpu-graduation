"""Check the tracking architecture used by the four training entry points."""

import io
import sys
import unittest
from pathlib import Path

import torch

from training.cli import parse_args
from training.environments import make_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cleanrl"))
from cleanrl.vehicle_network import TrackingFusion, checkpoint_network, network_spec
from cleanrl.vehicle_offpolicy import TwinCritics, make_actor
from cleanrl.vehicle_ppo import Agent


def environment(*options):
    _, args, _, _ = parse_args("rarl", ["train", *options, "--num-parallel", "8", "--device", "cpu"])
    return make_env(args)


class TrackingNetworkTests(unittest.TestCase):
    def test_default_shapes_and_gradient_flow(self):
        env = environment()
        spec = network_spec(env)
        self.assertEqual(spec["groups"], [38, 56, 36])
        for actions in (9, 19):
            policy = Agent(env.num_states, actions, 64, network=spec)
            for tower in (policy.actor_mean, policy.critic):
                self.assertIsInstance(tower, TrackingFusion)
                self.assertEqual([tower.current[0].in_features, tower.preview[0].in_features,
                                  tower.history[0].in_features], [38, 56, 36])
                self.assertEqual([tower.fusion[0].in_features, tower.fusion[0].out_features,
                                  tower.fusion[2].out_features], [320, 256, 128])
                obs = torch.randn(8, env.num_states, requires_grad=True)
                tower(obs).square().mean().backward()
                for grad in obs.grad.split(env.observation_groups, -1):
                    self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            self.assertFalse(set(policy.actor_mean.parameters()) & set(policy.critic.parameters()))

    def test_dynamic_observation_and_checkpoint(self):
        env = environment("--preview-points", "6", "--preview-dt", ".5")
        obs = env.reset()
        spec = network_spec(env)
        self.assertEqual(spec["groups"], [38, 42, 36])
        agent = Agent(env.num_states, env.num_actions, 64, network=spec)
        stream = io.BytesIO()
        torch.save({"network": spec, "agent": agent.state_dict()}, stream)
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True)
        restored = Agent(env.num_states, env.num_actions, 64, network=checkpoint_network(env, checkpoint))
        restored.load_state_dict(checkpoint["agent"])
        torch.testing.assert_close(agent.actor_mean(obs), restored.actor_mean(obs), rtol=0, atol=0)
        torch.testing.assert_close(agent.value(obs), restored.value(obs), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "observation groups"):
            checkpoint_network(env, {"network": {**spec, "groups": [42, 38, 36]}})

    def test_offpolicy_q_actions_are_separate_from_history(self):
        env = environment()
        spec = network_spec(env)
        obs = env.reset()
        for algorithm in ("sac", "td3"):
            actor = make_actor(algorithm, env.num_states, 9, 256, spec)
            actions = actor(obs)
            self.assertEqual(actions.shape, (env.n, 9))
            critics = TwinCritics(env.num_states, 9, 256, spec)
            self.assertEqual(critics.q1.splits, (38, 56, 36, 9))
            self.assertEqual(critics.q2.fusion[0].in_features, 329)
            q1, q2 = critics(obs, actions)
            grad, = torch.autograd.grad((q1 + q2).sum(), actions)
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_fixed_tasks_and_older_weights(self):
        for task in ("fixed_circle_iwd", "moose", "singlelane"):
            self.assertIsNone(network_spec(environment(task)))
        self.assertIsNone(checkpoint_network(environment(), {}))
