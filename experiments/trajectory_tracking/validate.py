"""Nominal closed-loop sanity check for the sampler, independent of any learned policy."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from envs.trajectory_tracking import TrajectoryTrackingEnv


@torch.no_grad()
def validate(device, n, seed):
    env = TrajectoryTrackingEnv("sport_sedan_ev", n, device, train=False, random_seed=seed)
    env.reset()
    peak = env.s.new_zeros(n)
    updates = torch.zeros_like(env.step_count)
    active = torch.ones_like(env.step_count, dtype=torch.bool)
    for _ in range(env.max_steps):
        # Use the same discrete preview as the policy. Pure pursuit near 10 m
        # with yaw-rate damping, plus proportional speed
        # feedback and a rolling-resistance allowance shared across four wheels.
        u = torch.zeros_like(env.u)
        distance = env.preview[..., :2].norm(dim=-1)
        score = (distance - 10.).abs().masked_fill(~env.preview[..., -1].bool(), torch.inf)
        index = score.argmin(dim=1)
        x, y = env.preview[torch.arange(n, device=env.device), index, :2].unbind(1)
        k = 2 * y / (x.square() + y.square()).clamp_min(1.)
        u[:, 0] = torch.atan(env.plans.wheelbase[:, 0] * k) + .15 * (env.reference[:, 3] * env.es[:, 6] - env.s[:, 5])
        u[:, 1:5] = ((.14 - .9 * env.speed_error) * env.p_body[:, 2] * env.p_body[:, 7] / 4)[:, None]
        _, _, done, info = env.step(u, auto_reset=False)
        # Only the first episode per row counts, including any early failures.
        peak = torch.maximum(peak, torch.where(active, info["lateral_error"], 0.))
        updates = torch.where(active, env.plans.updates, updates)
        active &= ~(done.bool() & ~info["time_outs"])
        env.reset_done_envs()

    print(f"seed={seed}  completed={active.sum().item()}/{n}  "
          f"replans={updates.min().item()}..{updates.max().item()}  "
          f"median_peak_lateral_m={peak.median().item():.4f}  max_peak_lateral_m={peak.max().item():.4f}")
    return bool(active.all())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-parallel", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    if not validate(args.device, args.num_parallel, args.seed):
        sys.exit(1)
