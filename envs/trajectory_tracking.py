"""Route-independent lower-level tracking of rolling local plans."""

import math

import numpy as np
import torch

from .integrated_control import IntegratedControlEnv
from .planning_clock import PlanningClock
from .reference_trajectory import ReferenceBatch, rotate, wrap
from .tracking_observation import MotionHistory, preview_grid
from .rewards import combine_rewards, control_rewards, reward_signals, ride_rewards


class TrajectoryTrackingEnv(IntegratedControlEnv):
    scene_label = "通用轨迹跟踪"
    lateral_limit = 3.
    tracking_columns = (
        "reference_x_m", "reference_y_m", "reference_yaw_rad", "curvature_m_inv", "target_speed_m_s",
        "lateral_error_m", "heading_error_rad", "speed_error_m_s", "lltr_front", "lltr_rear",
        "util_fr", "util_fl", "util_rr", "util_rl", "drive_work_j", "suspension_work_j",
        "external_plan", "plan_updates", "remaining_m", "remaining_s", "plan_age_s", "control_time_s", "plan_delay_s", "planner_due", "failed", "time_out",
    )

    def __init__(self, preset_name, n, device, *, episode_seconds=10., preview_points=None,
                 preview_dt=None, preview_horizon=None, replan_period=.5, control_dt=None,
                 integration_dt=None, **kwargs):
        if control_dt is not None:
            if "dt" in kwargs and kwargs["dt"] != control_dt:
                raise ValueError("control_dt and dt refer to the same control period")
            kwargs["dt"] = control_dt
        if integration_dt is None and kwargs.get("rk4_substeps") is None and kwargs.get("solver") in (None, "rk4"):
            integration_dt = min(.005, kwargs.get("dt", .01))
        kwargs["integration_dt"] = integration_dt
        super().__init__(preset_name, n, device, **kwargs)
        if not math.isfinite(episode_seconds) or episode_seconds <= 0:
            raise ValueError("episode_seconds must be positive and finite")
        self.max_steps = math.ceil(episode_seconds / self.dt)
        count, interval = preview_grid(preview_points, preview_dt, preview_horizon)
        self.preview_dt = interval
        self.preview_horizon = count * interval
        self.clock = PlanningClock(self, replan_period)
        self.replan_period = replan_period
        self.replan_steps = math.ceil(replan_period / self.dt - 1e-12)  # maximum gap
        self.preview_times = [interval * i for i in range(1, count + 1)]
        self.offsets = self._tensor(self.preview_times)
        self.preview_columns = tuple(
            f"preview_{index}_{name}" for index in range(1, count + 1)
            for name in ("x_m", "y_m", "sin_yaw", "cos_yaw", "curvature_m_inv", "speed_m_s", "valid")
        )
        self.history = MotionHistory(self)
        self.plans = ReferenceBatch(self, kwargs.get("random_seed"))
        self.tracking_config = {
            "preview_times_s": self.preview_times, "history_times_s": self.history.seconds,
            "replan_period_s": self.replan_period,
        }
        self.is_done = torch.zeros_like(self.step_count, dtype=torch.uint8)
        feedback_scale = torch.cat((
            self._tensor([1., .3, 5., 30., .04, 30., 5., 1., .2,
                          .1, .2, .2, 1., 1., 1., *([.1] * 4), *([1.] * 4), *([.2] * 4), 1., 1.]),
            self.action_scale,
        ))
        preview_scale = self._tensor([
            [30 * t, 2 + 2 * t**2, 1., 1., .04, 30., 1.] for t in self.preview_times
        ]).flatten()
        scales = (feedback_scale, preview_scale, self.history.scale)
        self.observation_groups = tuple(scale.numel() for scale in scales)
        self.obs_scale = torch.cat(scales)
        self.num_states = self.obs_scale.numel()
        self.observation_space = self.box_class(
            low=-np.inf, high=np.inf, shape=(self.num_states,), dtype=self.observation_space.dtype,
        )
        self.state_space = self.observation_space
        lf, lr = self.p_body[:, :2].unbind(1)
        front, rear = self.chassis["front_track"], self.chassis["rear_track"]
        self.corner_x = torch.stack((lf, lf, -lr, -lr), 1)
        self.corner_y = torch.stack((-front, front, -rear, rear), 1) / 2
        self.rollout_recorder.metadata.update({
            **self.tracking_config, "observation_scale": self.obs_scale.tolist(),
            "control_dt_s": self.dt, "integration_dt_s": self.integration_dt,
            "integration_steps_s": list(self.integration_steps),
        })

    def _start(self, rows):
        self.clock.reset(rows)
        count = len(rows)
        if self.initial_state is not None:
            state = self.make_initial_state(self.initial_state)[rows]
            self.plans.reset(rows, state[:, :3])
            return state
        planar = self.s.new_zeros(count, 6)
        self.plans.reset(rows, planar[:, :3])
        planar[:, 3] = self.plans.cruise[rows, 0]
        if self.train:
            noise = planar.new_empty(count, 3).uniform_(-1, 1)
            planar[:, 1] = .35 * noise[:, 0]
            planar[:, 2] = .05 * noise[:, 1]
            planar[:, 3] += noise[:, 2]
        state = planar.new_zeros(count, 24)
        state[:, :6] = planar
        state[:, 20:] = (planar[:, 3:4] * planar[:, 2:3].cos()) / self.p_body[rows, 7:8]
        return state

    def reset_state(self):
        return self._start(torch.arange(self.n, device=self.device))

    def reset_done_envs(self):
        mask = self.is_done.bool()
        rows = mask.nonzero().flatten()
        if not rows.numel():
            return self.current_obs
        self.randomize(mask)
        if self.adversary is not None:
            self.adversary.reset(mask)
        if self.disturbance is not None:
            self.disturbance[rows] = 0
        self.step_count[rows] = 0
        self.s = self.s.clone()
        self.s[rows] = self._start(rows)
        self.u = self.u.clone()
        self.u[rows] = 0
        self.last_steer[rows] = 0
        self.filtered_steer[rows] = 0
        self.prev_xy = torch.where(mask[:, None], self.s[:, :2], self.prev_xy)
        self.prev_action = torch.where(mask[:, None], self.u, self.prev_action)
        self.dynamics = self.make_dynamics()
        self.es = torch.where(mask[:, None], self.dynamics.compute_extended_state(self.s), self.es)
        self.current_obs = self.obs()
        return self.current_obs

    @property
    def sim_time_s(self):
        return self.step_count.double() * self.dt

    @property
    def planner_due(self):
        return self.clock.due(self.step_count) & ~self.is_done.bool()

    def planning_request(self, env_ids=None):
        """Capture the due rows, or a specified subset, at this control boundary."""
        if self.current_obs is None:
            raise RuntimeError("Call reset before capturing a planning request")
        rows = self.planner_due.nonzero().flatten() if env_ids is None else self._rows(env_ids)
        return self.clock.capture(self, rows)

    def _rows(self, env_ids):
        if self.current_obs is None:
            raise RuntimeError("Call reset before installing a reference")
        rows = torch.arange(self.n, device=self.device) if env_ids is None else torch.as_tensor(
            env_ids, device=self.device)
        if (rows.ndim != 1 or rows.dtype not in (torch.int32, torch.int64) or not rows.numel()
                or rows.unique().numel() != rows.numel() or ((rows < 0) | (rows >= self.n)).any()):
            raise ValueError("env_ids must be unique valid row indices")
        if self.is_done[rows].any():
            raise ValueError("Reset terminated rows before updating their plans")
        return rows

    @torch.no_grad()
    def update_reference(self, points, env_ids=None, *, frame="ego", times_s=None, request=None):
        """Install [B,K,4] (x, y, yaw, speed) knots, returning fresh full observations.

        For delayed output pass the original planning_request. Its timestamp
        and pose define time zero and the ego frame. Without it, both refer to
        this control boundary. Legacy [B,K,3] paths have no time deadline.
        """
        if request is not None and env_ids is not None:
            raise ValueError("The planning request already specifies the selected rows")
        rows = self._rows(request.env_ids if request is not None else env_ids)
        if request is None:
            request = self.clock.capture(self, rows)
        else:
            self.clock.validate(request, self.step_count)
        self.plans.replace(rows, self._tensor(points), self.s[rows, :3], frame, self.step_count,
                           request, None if times_s is None else self._tensor(times_s))
        self.clock.last_source[rows] = request.steps
        self.current_obs = self.obs()
        return self.current_obs

    def step(self, action, *, auto_reset=True, **kwargs):
        if auto_reset:
            self.reset_done_envs()
        self.history.record(self)
        return super().step(action, auto_reset=False, **kwargs)

    def obs(self):
        xy, yaw = self.s[:, :2], self.s[:, 2]
        self.station, self.reference, ahead, mask, self.remaining_s = self.plans.sample(
            xy, self.offsets, self.step_count)
        self.remaining = self.plans.arc[:, -1] - self.station[:, 0]
        heading, k, target = self.reference[:, 2:].unbind(1)
        self.lateral = rotate(xy - self.reference[:, :2], -heading)[:, 1]
        self.heading_error = wrap(yaw - heading)
        self.speed_error = self.es[:, 6] - target
        self._tyre_diagnostics()
        local = rotate(ahead[..., :2] - xy[:, None], -yaw[:, None])
        angle = ahead[..., 2] - yaw[:, None]
        self.preview = torch.cat((local, angle.sin()[..., None], angle.cos()[..., None],
                                  ahead[..., 3:], mask[..., None]), -1)
        self.preview = self.preview.masked_fill(~mask[..., None], 0.)
        self.past = self.history.read(self)
        body_velocity = rotate(self.s[:, 3:5], -yaw)
        raw = torch.cat((
            torch.stack((self.lateral, self.heading_error, self.speed_error, target, k), 1),
            body_velocity, self.s[:, 5:6], self.es[:, 7:8], self.s[:, 6:20],
            self.es[:, 16:20], self.lltr, self.u, self.preview.flatten(1), self.past.flatten(1),
        ), 1)
        finite = torch.isfinite(raw).all(1) & torch.isfinite(self.s).all(1) & torch.isfinite(self.es).all(1)
        failed = (~finite | (self.lateral.abs() > self.lateral_limit) | (self.heading_error.abs() > .9)
                  | (self.s[:, 7:9].abs() > .7).any(1)
                  | ((self.step_count * self.dt > 1.) & (body_velocity[:, 0] < .2 * target)))
        self.exhausted = (self.remaining <= 1e-4) | ((self.remaining_s <= 1e-6) & self.plans.timed)
        timeout = ~failed & ((self.step_count >= self.max_steps) | self.exhausted)
        self.is_done = failed.byte() + 2 * timeout.byte()
        return torch.where(finite[:, None], raw / self.obs_scale, 0.)

    def actuator_work(self):
        # Absolute mechanical work, without assuming an electrical recovery model.
        corner_rate = (self.s[:, 9:10] + self.corner_y * self.s[:, 10:11]
                       - self.corner_x * self.s[:, 11:12])
        relative_rate = corner_rate - self.s[:, 16:20]
        drive = (self.u[:, 1:5] * self.s[:, 20:24]).abs().sum(1)
        suspension = (self.u[:, 5:9] * relative_rate).abs().sum(1)
        return drive * self.dt, suspension * self.dt

    def reward(self):
        yaw, k, target = self.reference[:, 2:].unbind(1)
        ds = rotate(self.s[:, :2] - self.prev_xy, -yaw)[:, 0]
        drive, suspension = self.actuator_work()
        normalizer = self.p_body[:, 2] * self.p_body[:, 4] * self.dt
        total, self.reward_components = combine_rewards(
            self.is_done == 1, 40.,
            tracking={
                "progress": (ds / (target * self.dt)).clamp(-1, 1),
                "lateral": -0.8 * self.lateral.square(),
                "heading": -0.45 * (self.heading_error / .25).square(),
                "speed": -0.5 * (self.speed_error / 4.).clamp(-3, 3).square(),
                "yaw_rate": -0.15 * ((self.s[:, 5] - target * k) / .35).clamp(-3, 3).square(),
            },
            stability={
                "sideslip": -0.25 * (self.es[:, 7] / .15).clamp(-3, 3).square(),
                "load_transfer": -((self.lltr.abs().amax(1) - .6).relu() / .4).square(),
                "tyre_utilization": -0.2 * ((self.utilization - .9).relu() / .1).square().mean(1),
            },
            ride=ride_rewards(self.s, self.es, self.p_body[:, 4]),
            control=control_rewards(self.u / self.action_scale, self.prev_action / self.action_scale),
            energy={"drive": -0.1 * drive / (normalizer * target),
                    "suspension": -0.2 * suspension / normalizer},
        )
        return total

    def done(self):
        return self.is_done

    def info(self):
        return {
            "time_outs": self.is_done == 2, "reference_exhausted": self.exhausted,
            "lateral_error": self.lateral.abs(), "heading_error": self.heading_error.abs(),
            "speed_error": self.speed_error.abs(), "speed": self.es[:, 6],
            **{f"reward_{key}": value for key, value in self.reward_components.items()},
        }

    def tracking_signals(self):
        drive, suspension = self.actuator_work()
        return torch.cat((
            self.reference, torch.stack((self.lateral, self.heading_error, self.speed_error), 1),
            self.lltr, self.utilization, torch.stack((drive, suspension, self.plans.external,
                                                     self.plans.updates, self.remaining, self.remaining_s,
                                                     (self.step_count - self.plans.issued) * self.dt,
                                                     self.step_count * self.dt, self.plans.delay, self.planner_due,
                                                     self.is_done == 1, self.is_done == 2), 1),
        ), 1)

    def rollout_signals(self):
        return {
            **super().rollout_signals(),
            "tracking": (self.tracking_columns, self.tracking_signals()),
            "preview": (self.preview_columns, self.preview.flatten(1)),
            "rewards": reward_signals(self),
        }
