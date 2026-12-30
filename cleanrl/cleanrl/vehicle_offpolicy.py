# Adapted from CleanRL's sac_continuous_action.py and td3_continuous_action.py.
# Copyright (c) 2019 CleanRL developers. Distributed under the MIT license in LICENSE.

"""SAC and TD3 for the batched Torch vehicle environment."""

import math
import pickle
from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .vehicle_checkpoint import env_metadata, save_checkpoint
from .vehicle_network import checkpoint_network, network_spec, make_mlp


CHECKPOINT_FORMAT = "cleanrl_14dof_offpolicy"
CHECKPOINT_VERSION = 1


class Transitions(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    terminated: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity, observation_size, action_size, device):
        self.capacity = capacity
        self.device = torch.device(device)
        self.position = 0
        self.size = 0
        self.data = Transitions(
            torch.empty((capacity, observation_size), device=device, dtype=torch.float32),
            torch.empty((capacity, action_size), device=device, dtype=torch.float32),
            torch.empty(capacity, device=device, dtype=torch.float32),
            torch.empty((capacity, observation_size), device=device, dtype=torch.float32),
            torch.empty(capacity, device=device, dtype=torch.bool),
        )

    def add(self, batch):
        count = batch.observations.shape[0]
        first = max(0, count - self.capacity)
        # Keep the latest rows even when one vector step exceeds the buffer size.
        indices = (self.position + torch.arange(first, count, device=self.device)) % self.capacity
        for storage, values in zip(self.data, batch):
            storage[indices] = values[first:]
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size):
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return Transitions(*(storage[indices] for storage in self.data))


def mlp(input_size, hidden_size, output_size, network=None):
    return make_mlp(input_size, output_size, (hidden_size, hidden_size), network=network)


class SACActor(nn.Module):
    def __init__(self, observation_size, action_size, hidden_size, network=None):
        super().__init__()
        self.network = mlp(observation_size, hidden_size, 2 * action_size, network)

    def forward(self, observation):
        mean, _ = self.network(observation).chunk(2, dim=-1)
        return mean.tanh()

    def sample(self, observation, log_std_min, log_std_max):
        mean, log_std = self.network(observation).chunk(2, dim=-1)
        log_std = log_std_min + (log_std_max - log_std_min) * (log_std.tanh() + 1) / 2
        normal = Normal(mean, log_std.exp(), validate_args=False)
        latent = normal.rsample()
        # Stable log-Jacobian for tanh, including near saturated actions.
        log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
        log_prob = (normal.log_prob(latent) - log_jacobian).sum(-1)
        return latent.tanh(), log_prob


def make_actor(algorithm, observation_size, action_size, hidden_size, network=None):
    if algorithm == "sac":
        return SACActor(observation_size, action_size, hidden_size, network)
    return nn.Sequential(mlp(observation_size, hidden_size, action_size, network), nn.Tanh())


class TwinCritics(nn.Module):
    def __init__(self, observation_size, action_size, hidden_size, network=None):
        super().__init__()
        self.q1 = mlp(observation_size + action_size, hidden_size, 1, network)
        self.q2 = mlp(observation_size + action_size, hidden_size, 1, network)

    def forward(self, observation, action):
        inputs = torch.cat((observation, action), dim=-1)
        return self.q1(inputs).squeeze(-1), self.q2(inputs).squeeze(-1)


def optimize(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


@torch.no_grad()
def update_target(target, online, tau):
    for target_param, online_param in zip(target.parameters(), online.parameters()):
        target_param.lerp_(online_param, tau)


class Agent:
    def __init__(self, algorithm, observation_size, action_size, hidden_size, device, config, *, network=None):
        self.is_sac = algorithm == "sac"
        self.config = config
        learning_rate = config["learning_rate"]
        if not math.isfinite(learning_rate) or learning_rate <= 0 or not 0 < config["tau"] <= 1:
            raise ValueError("Off-policy learning_rate must be positive and finite, and tau must be in (0, 1]")
        if self.is_sac:
            self.log_std_bounds = config["log_std_min"], config["log_std_max"]
            if not self.log_std_bounds[0] < self.log_std_bounds[1] or config["initial_alpha"] <= 0:
                raise ValueError("SAC requires log_std_min < log_std_max and positive initial_alpha")
        elif config["policy_delay"] < 1 or min(
            config["policy_noise"], config["noise_clip"], config["exploration_noise"],
        ) < 0:
            raise ValueError("TD3 requires positive policy_delay and nonnegative noise settings")
        self.actor = make_actor(algorithm, observation_size, action_size, hidden_size, network).to(device)
        self.critics = TwinCritics(observation_size, action_size, hidden_size, network).to(device)
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=learning_rate)
        self.updates = 0
        if self.is_sac:
            self.target_entropy = -action_size
            self.log_alpha = nn.Parameter(torch.tensor(math.log(config["initial_alpha"]), device=device))
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)
        else:
            self.target_actor = deepcopy(self.actor).requires_grad_(False)

    def explore(self, observation):
        if self.is_sac:
            return self.actor.sample(observation, *self.log_std_bounds)[0]
        action = self.actor(observation)
        return (action + self.config["exploration_noise"] * torch.randn_like(action)).clamp(-1, 1)

    @torch.no_grad()
    def next_value(self, observation):
        if self.is_sac:
            action, log_prob = self.actor.sample(observation, *self.log_std_bounds)
            q1, q2 = self.target_critics(observation, action)
            return torch.minimum(q1, q2) - self.log_alpha.exp() * log_prob

        action = self.target_actor(observation)
        noise_clip = self.config["noise_clip"]
        noise = (self.config["policy_noise"] * torch.randn_like(action)).clamp(-noise_clip, noise_clip)
        q1, q2 = self.target_critics(observation, (action + noise).clamp(-1, 1))
        return torch.minimum(q1, q2)

    def update(self, batch, gamma):
        next_value = self.next_value(batch.next_observations)
        # At timeouts, bootstrap from the final observation before reset.
        target = batch.rewards + gamma * next_value.masked_fill(batch.terminated, 0.0)
        q1, q2 = self.critics(batch.observations, batch.actions)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        optimize(self.critic_optimizer, critic_loss)
        self.updates += 1

        if self.is_sac or self.updates % self.config["policy_delay"] == 0:
            self.critics.requires_grad_(False)
            self.update_actor(batch.observations)
            self.critics.requires_grad_(True)
            update_target(self.target_critics, self.critics, self.config["tau"])
        return critic_loss.detach()

    def update_actor(self, observation):
        if self.is_sac:
            action, log_prob = self.actor.sample(observation, *self.log_std_bounds)
            q1, q2 = self.critics(observation, action)
            actor_loss = (self.log_alpha.detach().exp() * log_prob - torch.minimum(q1, q2)).mean()
            optimize(self.actor_optimizer, actor_loss)
            alpha_loss = -(self.log_alpha.exp() * (log_prob.detach() + self.target_entropy)).mean()
            optimize(self.alpha_optimizer, alpha_loss)
        else:
            inputs = torch.cat((observation, self.actor(observation)), dim=-1)
            optimize(self.actor_optimizer, -self.critics.q1(inputs).mean())
            update_target(self.target_actor, self.actor, self.config["tau"])


@torch.no_grad()
def collect_step(env, replay, agent, observation, warmup):
    if warmup:
        action = observation.new_empty((env.n, env.num_actions)).uniform_(-1, 1)
    else:
        action = agent.explore(observation)
    # Some batched environments reuse their observation storage during step/reset.
    previous_obs = observation.clone()
    final_obs, reward, done, info = env.step(action * env.action_scale, auto_reset=False)
    done = done.bool()
    reward = reward.float()
    replay.add(Transitions(previous_obs, action, reward, final_obs.float(), done & ~info["time_outs"].bool()))
    return env.reset_done_envs().float(), reward, done


def train(args, env, config, directory):
    if args.buffer_size <= 0 or args.batch_size <= 0 or args.learning_starts < 0:
        raise ValueError("SAC/TD3 require positive buffer and batch sizes and nonnegative learning starts")
    checkpoints = directory / "checkpoints"
    latest = checkpoints / "latest.pt"
    metadata = env_metadata(args, env)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        observation = env.reset().float()

    hidden_size = 4 * args.mlp_size_last
    network = network_spec(env)
    agent = Agent(args.algorithm, env.num_states, env.num_actions, hidden_size, env.device, config, network=network)
    replay = ReplayBuffer(args.buffer_size, env.num_states, env.num_actions, env.device)
    episode_returns = observation.new_zeros(env.n)
    global_step = 0
    name = args.algorithm.upper()
    for epoch in range(1, args.epochs + 1):
        return_sum = observation.new_zeros(())
        episode_count = observation.new_zeros(())
        critic_loss = None
        for _ in range(args.horizon):
            observation, reward, done = collect_step(
                env, replay, agent, observation, warmup=global_step < args.learning_starts,
            )
            global_step += env.n
            if global_step >= args.learning_starts:
                critic_loss = agent.update(replay.sample(args.batch_size), args.gamma)

            if not args.quiet:
                episode_returns.add_(reward)
                return_sum += torch.where(done, episode_returns, 0.0).sum()
                episode_count += done.sum()
                episode_returns.masked_fill_(done, 0.0)

        if not args.quiet:
            message = f"Epoch {epoch}/{args.epochs} | steps {global_step} | updates {agent.updates}"
            if critic_loss is not None:
                message += f" | critic loss {critic_loss.item():.4f}"
            if episode_count.item():
                message += f" | mean episodic return {(return_sum / episode_count).item():.2f}"
            print(message)

        if epoch == args.epochs or (args.save_freq and epoch % args.save_freq == 0):
            payload = {
                "format": CHECKPOINT_FORMAT,
                "version": CHECKPOINT_VERSION,
                "algorithm": args.algorithm,
                "metadata": metadata,
                "network": network,
                "epoch": epoch,
                "global_step": global_step,
                "gradient_steps": agent.updates,
                "hidden_size": hidden_size,
                "actor": agent.actor.state_dict(),
            }
            save_checkpoint(checkpoints / f"epoch_{epoch}.pt", payload)
            save_checkpoint(latest, payload)
    print(f"Saved 14DOF {name} checkpoint to {latest}")


def load_actor(args, env, path):
    name = args.algorithm.upper()
    try:
        checkpoint = torch.load(path, map_location=env.device, weights_only=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"14DOF {name} checkpoint not found at {path}") from exc
    except (pickle.UnpicklingError, RuntimeError, EOFError, OSError) as exc:
        raise ValueError(f"Could not load 14DOF {name} checkpoint at {path} ({exc})") from exc
    if (not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT
            or checkpoint.get("version") != CHECKPOINT_VERSION):
        raise ValueError(f"Incompatible 14DOF {name} checkpoint format at {path} (expected v{CHECKPOINT_VERSION})")
    if checkpoint.get("algorithm") != args.algorithm:
        raise ValueError(f"Checkpoint at {path} uses {checkpoint.get('algorithm')!r}, expected {args.algorithm!r}")
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Missing 14DOF {name} checkpoint metadata at {path}")
    mismatches = [
        f"{key} (saved {metadata.get(key)!r}, requested {value!r})"
        for key, value in env_metadata(args, env).items() if key not in metadata or metadata[key] != value
    ]
    if mismatches:
        raise ValueError(f"14DOF {name} checkpoint mismatch at {path} ({', '.join(mismatches)})")

    hidden_size = checkpoint.get("hidden_size")
    weights = checkpoint.get("actor")
    if type(hidden_size) is not int or hidden_size <= 0 or not isinstance(weights, dict):
        raise ValueError(f"Invalid 14DOF {name} actor in checkpoint at {path}")
    network = checkpoint_network(env, checkpoint)
    actor = make_actor(args.algorithm, env.num_states, env.num_actions, hidden_size, network).to(env.device)
    try:
        actor.load_state_dict(weights)
    except RuntimeError as exc:
        raise ValueError(f"14DOF {name} weights at {path} do not match the saved actor architecture") from exc
    return actor.eval()


@torch.no_grad()
def evaluate(args, env, directory):
    path = args.checkpoint
    actor = load_actor(args, env, path)
    observation = env.reset().float()
    max_steps = args.max_eval_steps if args.max_eval_steps is not None else env.max_steps
    for step in range(1, max_steps + 1):
        physical_action = actor(observation) * env.action_scale
        observation, _, done, _ = env.step(physical_action, auto_reset=False)
        env.render()
        if done[0].item():
            break
        if env.n > 1 and step < max_steps:
            observation = env.reset_done_envs()
        observation = observation.float()
    pth_path, csv_path = env.save_rollout(output_dir=directory)
    print(f"Saved 14DOF rollout from {path} ({step} steps) to {pth_path} and {csv_path}")
