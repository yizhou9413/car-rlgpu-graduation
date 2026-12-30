"""Batched adaptation of safe-control-gym/rarl/rarl.py (Dynamic Systems Lab, MIT).

One epoch executes update_agent then update_adversary. Each PPO update
collects fresh transitions against a frozen, stochastic opponent.
"""

import pickle
import time

import torch

from .vehicle_checkpoint import env_metadata, save_checkpoint
from .vehicle_network import checkpoint_network, network_spec
from .vehicle_ppo import Agent, Rollout, collect_rollout, update_policy


CHECKPOINT_FORMAT = "vehicle_rarl"
CHECKPOINT_VERSION = 1


def train(args, env, config, directory):
    from torch.utils.tensorboard import SummaryWriter

    observation = env.reset()
    network = network_spec(env)
    protagonist = Agent(env.num_states, env.num_actions, args.mlp_size_last, network=network).to(env.device)
    adversary = Agent(env.num_states, env.adversary.size, args.mlp_size_last,
                      env.adversary.mask, network=network).to(env.device)
    active = bool(env.adversary.groups)
    phases = [
        ("protagonist", protagonist, adversary if active else None, args.agent_iterations,
         config["learning_rate"], env.num_actions),
    ]
    if active:
        phases.append(("adversary", adversary, protagonist, args.adversary_iterations,
                       config["adversary_learning_rate"], env.adversary.size))
    optimizers = {}
    rollouts = {}
    for role, policy, _, _, lr, size in phases:
        optimizers[role] = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
        rollouts[role] = Rollout.allocate(args.horizon, observation, size)

    episode_returns = observation.new_zeros(env.n)
    episode_lengths = observation.new_zeros(env.n)
    metadata = env_metadata(args, env)
    checkpoints = directory / "checkpoints"
    start = time.perf_counter()
    with SummaryWriter(log_dir=str(directory)) as writer:
        for epoch in range(1, args.epochs + 1):
            for role, policy, opponent, iterations, lr, _ in phases:
                policy.train()
                if opponent is not None:
                    opponent.eval()
                rollout = rollouts[role]
                for _ in range(iterations):
                    observation, completed = collect_rollout(
                        policy, env, rollout, observation, episode_returns, episode_lengths,
                        opponent=opponent, train_adversary=role == "adversary",
                    )
                    metrics = update_policy(policy, optimizers[role], rollout, args, config)
                    global_step = env.total_step_count * env.n
                    for name, value in zip(("policy_loss", "value_loss", "approx_kl"), metrics.tolist()):
                        writer.add_scalar(f"{role}/{name}", value, global_step)
                    writer.add_scalar(f"{role}/learning_rate", lr, global_step)
                    count, return_sum, length_sum = completed.tolist()
                    if count:
                        writer.add_scalar("charts/episodic_return", return_sum / count, global_step)
                        writer.add_scalar("charts/adversary_return", -return_sum / count, global_step)
                        writer.add_scalar("charts/episodic_length", length_sum / count, global_step)
                    if not args.quiet:
                        print(f"Epoch {epoch}/{args.epochs} | {role} | steps {global_step} | "
                              f"mean reward {rollout.rewards.mean().item():.4f}")
            writer.add_scalar("charts/steps_per_second", global_step / (time.perf_counter() - start), global_step)
            if epoch == args.epochs or (args.save_freq and epoch % args.save_freq == 0):
                payload = {
                    "format": CHECKPOINT_FORMAT,
                    "version": CHECKPOINT_VERSION,
                    "metadata": metadata,
                    "network": network,
                    "epoch": epoch,
                    "global_step": global_step,
                    "hidden_size": args.mlp_size_last,
                    "config": config,
                    "adv_groups": args.adv_groups,
                    "active_mask": env.adversary.mask,
                    "protagonist": protagonist.state_dict(),
                    "adversary": adversary.state_dict(),
                }
                save_checkpoint(checkpoints / f"epoch_{epoch}.pt", payload)
                save_checkpoint(checkpoints / "latest.pt", payload)
    print(f"Saved RARL policies to {checkpoints / 'latest.pt'}")


def load_checkpoint(args, env):
    try:
        checkpoint = torch.load(args.checkpoint, map_location=env.device, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as exc:
        raise ValueError(f"Could not read RARL checkpoint {args.checkpoint}: {exc}") from exc
    if (not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT
            or checkpoint.get("version") != CHECKPOINT_VERSION
            or not isinstance(checkpoint.get("config"), dict)
            or not isinstance(checkpoint.get("active_mask"), torch.Tensor)
            or checkpoint["active_mask"].dtype != torch.bool
            or not isinstance(checkpoint.get("hidden_size"), int) or checkpoint["hidden_size"] <= 0):
        raise ValueError(f"Incompatible RARL checkpoint: {args.checkpoint}")
    if checkpoint.get("metadata") != env_metadata(args, env):
        raise ValueError(f"RARL checkpoint does not match the task, vehicle or solver: {args.checkpoint}")
    return checkpoint


@torch.no_grad()
def evaluate(args, env, directory, *, checkpoint):
    hidden = checkpoint["hidden_size"]
    network = checkpoint_network(env, checkpoint)
    protagonist = Agent(env.num_states, env.num_actions, hidden, network=network).to(env.device)
    adversary = Agent(env.num_states, env.adversary.size, hidden, network=network).to(env.device)
    try:
        protagonist.load_state_dict(checkpoint["protagonist"])
        adversary.load_state_dict(checkpoint["adversary"])
    except (KeyError, RuntimeError, TypeError) as exc:
        raise ValueError(f"Invalid RARL policy weights in {args.checkpoint}: {exc}") from exc
    protagonist.eval()
    adversary.eval()
    observation = env.reset()
    for _ in range(args.max_eval_steps):
        command = protagonist.actor_mean(observation).tanh() * env.action_scale
        disturbance = adversary.actor_mean(observation).tanh() if env.adversary.groups else None
        observation, _, done, _ = env.step(command, auto_reset=False, adversary_action=disturbance)
        env.render()
        if done.item():
            break
    pth_path, csv_path = env.save_rollout(output_dir=directory)
    print(f"Saved RARL rollout to {pth_path} and {csv_path}")
