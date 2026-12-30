"""Per-episode planning clock and immutable capture metadata for delayed plans."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class PlanningRequest:
    env_ids: torch.Tensor
    episodes: torch.Tensor
    steps: torch.Tensor
    time_s: torch.Tensor
    pose: torch.Tensor


class PlanningClock:
    def __init__(self, env, period):
        if not math.isfinite(period) or not env.dt <= period <= env.preview_horizon:
            raise ValueError("replan_period must lie between the control period and the preview horizon")
        self.period = period
        self.dt = env.dt
        self.episodes = torch.zeros_like(env.step_count)
        self.last_source = torch.full_like(env.step_count, -1)

    def reset(self, rows):
        self.episodes[rows] += 1
        self.last_source[rows] = -1

    def cycle(self, steps):
        # Trigger at the first control boundary at or after k * period.
        # An absolute index avoids accumulating phase errors for fractional ratios.
        return torch.floor(steps.double() * (self.dt / self.period) + 1e-10).long()

    def due(self, steps):
        return self.cycle(steps) != self.cycle(steps - 1)

    def capture(self, env, rows):
        steps = env.step_count[rows]
        return PlanningRequest(rows.clone(), self.episodes[rows], steps, steps.double() * self.dt,
                               env.s[rows, :3].detach().clone())

    def validate(self, request, steps):
        rows = request.env_ids
        if ((request.episodes != self.episodes[rows]) | (request.steps > steps[rows])
                | (request.steps <= self.last_source[rows])).any():
            raise ValueError("Stale, repeated, future or previous-episode planning request")
