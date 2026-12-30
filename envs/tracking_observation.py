"""Controller sampling grid and a causal ring of measured ego motion."""

import math

import torch

from .reference_trajectory import rotate, wrap


def preview_grid(count=None, interval=None, horizon=None):
    """Resolve the time grid excluding t=0. Two settings determine the third."""
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("preview_points must be a positive integer")
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in (interval, horizon)):
        raise ValueError("preview_dt and preview_horizon must be finite and positive")
    if count is None and interval is not None and horizon is not None:
        count = round(horizon / interval)
        if count < 1:
            raise ValueError("preview_horizon must cover at least one preview interval")
    count = count or 8
    interval = interval or ((horizon or 4.) / count)
    if horizon is not None and not math.isclose(count * interval, horizon):
        raise ValueError("preview_horizon must equal preview_points * preview_dt")
    return count, interval


class MotionHistory:
    """Only step() records history. Updating a plan cannot modify prior feedback."""

    def __init__(self, env):
        delays = sorted({max(1, round(seconds / env.dt)) for seconds in (.1, .3)})
        self.seconds = [lag * env.dt for lag in delays]
        self.lags = torch.tensor(delays, device=env.device)
        self.buffer = env.s.new_zeros(max(delays), env.n, 7 + env.num_actions)
        self.scale = torch.cat((env._tensor([10., 2., 1., 1., 30., 1., .3, 5.]),
                                env.action_scale, env._tensor([1.]))).repeat(len(delays))

    def record(self, env):
        sample = torch.cat((env.s[:, :3], env.es[:, 6:7], env.lateral[:, None],
                            env.heading_error[:, None], env.speed_error[:, None], env.u), 1)
        self.buffer[env.total_step_count % len(self.buffer)].copy_(sample.detach())

    def read(self, env):
        # The per-row age masks all slots from a previous episode, even after
        # asynchronous resets. The ring index advances only on a physics step.
        index = (env.total_step_count - self.lags) % len(self.buffer)
        past = self.buffer.index_select(0, index).transpose(0, 1)
        valid = env.step_count[:, None] >= self.lags
        xy = rotate(past[..., :2] - env.s[:, None, :2], -env.s[:, 2:3])
        yaw = wrap(past[..., 2] - env.s[:, 2:3])
        values = torch.cat((xy, yaw.sin()[..., None], yaw.cos()[..., None],
                            past[..., 3:], valid[..., None]), -1)
        return values.masked_fill(~valid[..., None], 0.)
