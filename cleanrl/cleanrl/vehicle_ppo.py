# Adapted from https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py
# Copyright (c) 2019 CleanRL developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Continuous PPO for the vehicle project's batched Torch environment."""

import math
import pickle
import time
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .vehicle_checkpoint import env_metadata, save_checkpoint


CHECKPOINT_FORMAT = "cleanrl_vehicle_ppo"
CHECKPOINT_VERSION = 1


def make_mlp(input_size, output_size, hidden_sizes, output_gain):
    layers = []
    for hidden_size in hidden_sizes:
        layer = nn.Linear(input_size, hidden_size)
        nn.init.orthogonal_(layer.weight, math.sqrt(2.0))
        nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.Tanh()))
        input_size = hidden_size
    output = nn.Linear(input_size, output_size)
    nn.init.orthogonal_(output.weight, output_gain)
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


class Agent(nn.Module):
    def __init__(self, obs_size, action_size, hidden_size, action_mask=None):
        super().__init__()
        hidden_sizes = (4 * hidden_size, 2 * hidden_size, hidden_size)
        self.critic = make_mlp(obs_size, 1, hidden_sizes, output_gain=1.0)
        self.actor_mean = make_mlp(obs_size, action_size, hidden_sizes, output_gain=0.01)
        self.actor_logstd = nn.Parameter(torch.zeros(action_size))
        self.register_buffer("action_mask", action_mask, persistent=False)

    def value(self, observation):
        return self.critic(observation).squeeze(-1)

    def distribution(self, observation):
        return Normal(self.actor_mean(observation), self.actor_logstd.exp(), validate_args=False)

    def get_action_and_value(self, observation, latent_action=None, *, step_mask=None):
        mask = self.action_mask if step_mask is None else step_mask
        distribution = self.distribution(observation)
        if latent_action is None:
            latent_action = distribution.sample()
            if mask is not None:
                latent_action = latent_action.masked_fill(~mask, 0)
        # Store Gaussian samples so PPO can score even a numerically saturated tanh.
        log_jacobian = 2.0 * (math.log(2.0) - latent_action - F.softplus(-2.0 * latent_action))
        log_prob = distribution.log_prob(latent_action) - log_jacobian
        if mask is not None:
            # Exclude unused adversary dimensions from the PPO likelihood ratio.
            log_prob = log_prob.masked_fill(~mask, 0)
        return latent_action, log_prob.sum(-1), self.value(observation)


@dataclass
class Rollout:
    observations: torch.Tensor
    latent_actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    dones: torch.Tensor
    time_outs: torch.Tensor
    step_masks: Optional[torch.Tensor] = None

    @classmethod
    def allocate(cls, horizon, observation, action_size):
        shape = (horizon, observation.shape[0])
        return cls(
            observations=observation.new_empty((horizon, *observation.shape)),
            latent_actions=observation.new_empty((*shape, action_size)),
            log_probs=observation.new_empty(shape),
            rewards=observation.new_empty(shape),
            values=observation.new_empty(shape),
            next_values=observation.new_empty(shape),
            dones=torch.empty(shape, dtype=torch.bool, device=observation.device),
            time_outs=torch.empty(shape, dtype=torch.bool, device=observation.device),
        )


def compute_advantages(rewards, values, next_values, dones, time_outs, gamma, gae_lambda):
    # Use the value at the final timeout observation and stop GAE at all resets.
    bootstrap = torch.where(~dones | time_outs, next_values, 0.0)
    deltas = rewards + gamma * bootstrap - values
    advantages = torch.empty_like(rewards)
    last_advantage = torch.zeros_like(values[0])
    for step in reversed(range(rewards.shape[0])):
        last_advantage = deltas[step] + gamma * gae_lambda * (~dones[step]) * last_advantage
        advantages[step] = last_advantage
    return advantages


@torch.no_grad()
def collect_rollout(agent, env, rollout, observation, episode_returns, episode_lengths,
                    *, opponent=None, train_adversary=False):
    completed_returns = observation.new_zeros(())
    completed_lengths = observation.new_zeros(())
    completed_count = observation.new_zeros(())
    for step in range(rollout.rewards.shape[0]):
        rollout.observations[step] = observation
        step_mask = env.adversary.step_mask if train_adversary else None
        if step_mask is not None:
            # Save which rows chose the episode-constant parameters before env.step consumes them.
            if rollout.step_masks is None:
                rollout.step_masks = torch.empty_like(rollout.latent_actions, dtype=torch.bool)
            rollout.step_masks[step] = step_mask
        latent_action, log_prob, value = agent.get_action_and_value(observation, step_mask=step_mask)
        rollout.latent_actions[step] = latent_action
        rollout.log_probs[step] = log_prob
        rollout.values[step] = value

        protagonist = latent_action.tanh()
        step_options = {}
        if opponent is not None:
            adversary = opponent.distribution(observation).sample().tanh()
            if train_adversary:
                protagonist, adversary = adversary, protagonist
            step_options["adversary_action"] = adversary
        final_obs, reward, done, info = env.step(protagonist * env.action_scale, auto_reset=False, **step_options)
        done = done.bool()
        rollout.rewards[step] = -reward if train_adversary else reward
        rollout.dones[step] = done
        rollout.time_outs[step] = info["time_outs"]
        rollout.next_values[step] = agent.value(final_obs)
        observation = env.reset_done_envs()

        episode_returns.add_(reward)
        episode_lengths.add_(1)
        completed_returns += torch.where(done, episode_returns, 0.0).sum()
        completed_lengths += torch.where(done, episode_lengths, 0.0).sum()
        completed_count += done.sum()
        episode_returns.masked_fill_(done, 0.0)
        episode_lengths.masked_fill_(done, 0.0)
    return observation, torch.stack((completed_count, completed_returns, completed_lengths))


def update_policy(agent, optimizer, rollout, args, config):
    with torch.no_grad():
        advantages = compute_advantages(
            rollout.rewards, rollout.values, rollout.next_values, rollout.dones, rollout.time_outs,
            args.gamma, config["tau"],
        ).flatten()
        old_values = rollout.values.flatten()
        returns = advantages + old_values
        if config["normalize_advantage"] and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    observations = rollout.observations.flatten(0, 1)
    latent_actions = rollout.latent_actions.flatten(0, 1)
    old_log_probs = rollout.log_probs.flatten()
    step_masks = rollout.step_masks.flatten(0, 1) if rollout.step_masks is not None else None
    batch_size = observations.shape[0]
    clip = config["e_clip"]
    totals = observations.new_zeros(3)
    updates = 0
    for _ in range(args.mini_epochs):
        indices = torch.randperm(batch_size, device=observations.device)
        for minibatch in indices.split(args.num_parallel):
            _, log_prob, value = agent.get_action_and_value(
                observations[minibatch], latent_actions[minibatch],
                step_mask=step_masks[minibatch] if step_masks is not None else None,
            )
            log_ratio = log_prob - old_log_probs[minibatch]
            ratio = log_ratio.exp()
            pg_loss = -torch.minimum(
                advantages[minibatch] * ratio, advantages[minibatch] * ratio.clamp(1.0 - clip, 1.0 + clip),
            ).mean()

            value_error = (value - returns[minibatch]).square()
            if config["clip_value"]:
                clipped_value = old_values[minibatch] + (value - old_values[minibatch]).clamp(-clip, clip)
                value_error = torch.maximum(value_error, (clipped_value - returns[minibatch]).square())
            value_loss = 0.5 * value_error.mean()
            loss = pg_loss + config["critic_coef"] * value_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config["grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                totals += torch.stack((pg_loss, value_loss, approx_kl))
            updates += 1
    return totals / updates


def train(args, env, config, directory):
    from torch.utils.tensorboard import SummaryWriter

    observation = env.reset()
    agent = Agent(env.num_states, env.num_actions, args.mlp_size_last).to(env.device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=config["learning_rate"], eps=1e-5)
    rollout = Rollout.allocate(args.horizon, observation, env.num_actions)
    episode_returns = observation.new_zeros(env.n)
    episode_lengths = observation.new_zeros(env.n)
    metadata = env_metadata(args, env)
    checkpoints = directory / "checkpoints"
    latest = checkpoints / "latest.pt"
    start = time.perf_counter()

    with SummaryWriter(log_dir=str(directory)) as writer:
        for epoch in range(1, args.epochs + 1):
            if args.lr_schedule == "linear":
                fraction = 1.0 - (epoch - 1) / args.epochs
                optimizer.param_groups[0]["lr"] = config["learning_rate"] * fraction
            lr = optimizer.param_groups[0]["lr"]
            observation, completed = collect_rollout(
                agent, env, rollout, observation, episode_returns, episode_lengths,
            )
            metrics = update_policy(agent, optimizer, rollout, args, config)
            policy_loss, value_loss, approx_kl = metrics.tolist()
            episode_count, return_sum, length_sum = completed.tolist()
            global_step = epoch * args.horizon * env.n
            writer.add_scalar("charts/learning_rate", lr, global_step)
            writer.add_scalar("charts/steps_per_second", global_step / (time.perf_counter() - start), global_step)
            writer.add_scalar("losses/policy_loss", policy_loss, global_step)
            writer.add_scalar("losses/value_loss", value_loss, global_step)
            writer.add_scalar("losses/approx_kl", approx_kl, global_step)
            reached_score = False
            if episode_count:
                episodic_return = return_sum / episode_count
                writer.add_scalar("charts/episodic_return", episodic_return, global_step)
                writer.add_scalar("charts/episodic_length", length_sum / episode_count, global_step)
                reached_score = episodic_return >= args.score_to_win
            if not args.quiet:
                print(f"Epoch {epoch}/{args.epochs} | steps {global_step} | "
                      f"policy loss {policy_loss:.4f} | value loss {value_loss:.4f} | KL {approx_kl:.5f}")
            if args.lr_schedule == "adaptive":
                if approx_kl > 2.0 * config["kl_threshold"]:
                    optimizer.param_groups[0]["lr"] = max(lr / 1.5, 1e-6)
                elif approx_kl < 0.5 * config["kl_threshold"]:
                    optimizer.param_groups[0]["lr"] = min(lr * 1.5, 1e-2)

            finished = epoch == args.epochs or reached_score
            if finished or (args.save_freq and epoch % args.save_freq == 0):
                payload = {
                    "format": CHECKPOINT_FORMAT,
                    "version": CHECKPOINT_VERSION,
                    "metadata": metadata,
                    "epoch": epoch,
                    "global_step": global_step,
                    "hidden_size": args.mlp_size_last,
                    "agent": agent.state_dict(),
                }
                save_checkpoint(checkpoints / f"epoch_{epoch}.pt", payload)
                save_checkpoint(latest, payload)
            if finished:
                break
    print(f"Saved 14DOF PPO checkpoint to {latest}")


@torch.no_grad()
def evaluate(args, env, directory):
    path = args.checkpoint
    try:
        checkpoint = torch.load(path, map_location=env.device, weights_only=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"14DOF PPO checkpoint not found: {path}") from exc
    except (pickle.UnpicklingError, RuntimeError, EOFError) as exc:
        raise ValueError(f"Could not load 14DOF PPO checkpoint {path}: {exc}") from exc
    if (not isinstance(checkpoint, dict) or checkpoint.get("format") not in (CHECKPOINT_FORMAT, "cleanrl_fixed_circle_ppo")
            or checkpoint.get("version") != CHECKPOINT_VERSION):
        raise ValueError(f"{path} is incompatible with 14DOF PPO checkpoint format v{CHECKPOINT_VERSION}")
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"14DOF PPO checkpoint metadata is missing in {path}")
    mismatches = [
        f"{key}: checkpoint={metadata.get(key)!r}, requested={value!r}"
        for key, value in env_metadata(args, env).items() if metadata.get(key) != value
    ]
    if mismatches:
        raise ValueError(f"14DOF PPO checkpoint mismatch in {path} ({', '.join(mismatches)})")

    hidden_size = checkpoint.get("hidden_size")
    state_dict = checkpoint.get("agent")
    if not isinstance(hidden_size, int) or hidden_size <= 0 or not isinstance(state_dict, dict):
        raise ValueError(f"Invalid 14DOF PPO policy in {path}")
    agent = Agent(env.num_states, env.num_actions, hidden_size).to(env.device)
    try:
        agent.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise ValueError(f"14DOF PPO weights in {path} do not match the saved policy architecture") from exc
    agent.eval()
    observation = env.reset()
    max_steps = args.max_eval_steps if args.max_eval_steps is not None else env.max_steps
    for step in range(1, max_steps + 1):
        physical_action = agent.actor_mean(observation).tanh() * env.action_scale
        observation, _, done, _ = env.step(physical_action, auto_reset=False)
        env.render()
        if done.item():
            break
    pth_path, csv_path = env.save_rollout(output_dir=directory)
    print(f"Saved 14DOF rollout from {path} ({step} steps) to {pth_path} and {csv_path}")
