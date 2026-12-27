"""Batched 14-DOF path tracking shared by the single and double lane changes."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .rewards import combine_rewards, control_rewards, reward_signals, ride_rewards

sys.path.append(str(Path(__file__).resolve().parents[1] / "xcar-simulation"))
from gpu_vectorized_car_env import GPUVectorizedCarEnv


@dataclass(frozen=True)
class LaneRewardWeights:
    """Costs at 1 m lateral, 0.25 rad heading and 0.15 rad sideslip error.

    The last two costs apply at 0.30 rad/s and 0.10 rad at the finish.
    """

    lateral: float
    heading: float
    sideslip: float
    settle_yaw_rate: float
    settle_steer: float


class LaneChangeEnv(GPUVectorizedCarEnv):
    """World X is forward, Y is left. Each transition specifies start X, end X and signed ΔY."""

    target_speed = 20.0
    reward_on_eval = True
    reward_weights: LaneRewardWeights
    success_bonus = 30.
    failure_cost = 50.
    tracking_columns = (
        "reference_y_m", "reference_yaw_rad", "lateral_error_m", "heading_error_rad",
        "progress", "lltr_front", "lltr_rear", "util_fr", "util_fl", "util_rr", "util_rl",
        "success", "failed", "time_out",
    )
    noise_scale = None

    def __init__(self, preset_name, n, device, *, vehicle_model="14dof", obs_noise=False, **kwargs):
        if vehicle_model != "14dof":
            raise ValueError("Lane changes require the 14-DOF vehicle model")
        super().__init__(preset_name, n, device=device, vehicle_model=vehicle_model, drivetrain="iwd", **kwargs)
        self.num_states = 32
        self.observation_space = self.box_class(
            low=-np.inf, high=np.inf, shape=(self.num_states,), dtype=self.observation_space.dtype,
        )
        self.state_space = self.observation_space
        self.is_done = torch.zeros(n, dtype=torch.uint8, device=self.device)
        self.preview = self._tensor([0., 1., 3., 5.])
        self.reset_state_std = self._tensor([.3, .2, .03, .1])
        self.reset_action_std = self._tensor([.01, 1., 1., 1., 1.])
        self.steer_alpha = min(0.5, self.dt / (self.dt + 0.03))
        self.steer_step = 10.5 * self.dt
        self.steer_limit = self.preset_data["actuators"]["max_steer"]
        self.reset_torque = min(30., self.preset_data["actuators"]["max_torque"])
        self.perfect_trajectory = self._generate_perfect_trajectory()
        self.max_steps = int(1.5 * self.perfect_trajectory["num_steps"])
        self.rollout_recorder.metadata.update({
            "road_end_x_m": self.road_end_x, "target_speed_m_s": self.target_speed,
            "reference_xy_m": self.perfect_trajectory["states"][:, :2].tolist(),
        })
        # Keep SI measurements for rewards and logs. Scale policy inputs before the MLP.
        self.obs_scale = torch.cat((
            self._tensor([self.lateral_limit, self.heading_limit, *([self.lane_offset, 1.] * 3),
                          self.target_speed, self.target_speed, 1., self.target_speed, 1.]),
            self.action_scale,
            self._tensor([.1, .25, .25, 1., 1., 1., 1., 1., self.road_end_x, self.lane_offset]),
        ))
        self.obs_noise = self._tensor(self.noise_scale) if obs_noise and self.noise_scale else None
        self.rollout_recorder.metadata["observation_scale"] = self.obs_scale.tolist()

    def _generate_perfect_trajectory(self):
        """Sample the cosine transitions on a uniform spatial grid including both endpoints."""
        count = math.ceil(self.road_end_x / (self.target_speed * self.dt)) + 1
        x = torch.linspace(0, self.road_end_x, count, device=self.device, dtype=self.dtype)
        y, slope, second = torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)
        for start, end, shift in self.transitions:
            frequency = math.pi / (end - start)
            angle = ((x - start) * frequency).clamp(0, math.pi)
            inside = (x > start) & (x < end)
            y += shift * (1 - angle.cos()) / 2
            slope += inside * (shift * frequency / 2) * angle.sin()
            second += inside * (shift * frequency**2 / 2) * angle.cos()

        yaw_gradient = second / (1 + slope.square())
        states = x.new_zeros(count, self.dynamics_state_dim)
        states[:, 0], states[:, 1], states[:, 2] = x, y, slope.atan()
        states[:, 3] = self.target_speed
        states[:, 4] = slope * self.target_speed
        states[:, 5] = yaw_gradient * self.target_speed
        # Vertical positions in the current model are relative to equilibrium.
        body = self.p_body[0]
        track = torch.stack((self.chassis["front_track"][0], self.chassis["rear_track"][0]))
        corner_y = (track[:, None] * x.new_tensor([-.5, .5])).flatten()
        speed = torch.hypot(states[:, 3], states[:, 4])
        states[:, 20:24] = (speed[:, None] - states[:, 5:6] * corner_y) / body[7]
        actions = x.new_zeros(count, self.num_actions)
        curvature = yaw_gradient / torch.sqrt(1 + slope.square())
        actions[:, 0] = (curvature * body[:2].sum()).atan().clamp(-self.steer_limit, self.steer_limit)
        actions[:, 1:5] = self.reset_torque
        return {"states": states, "actions": actions, "num_steps": count}

    def get_trajectory_reference(self, x_positions):
        states = self.perfect_trajectory["states"]
        index = (self._tensor(x_positions) / self.road_end_x).clamp(0, 1) * (len(states) - 1)
        left = index.long().clamp(0, len(states) - 2)
        values = torch.lerp(states[left, 1:5], states[left + 1, 1:5], (index - left).unsqueeze(-1))
        return dict(zip(("y", "psi", "xd", "yd"), values.unbind(-1)))

    def get_trajectory_reference_multi(self, x_positions, offsets):
        return self.get_trajectory_reference(self._tensor(x_positions)[:, None] + self._tensor(offsets))

    def _tyre_diagnostics(self):
        # Use the tyre model's combined coefficient before additive force noise.
        # Dividing noisy Fx/Fy by Fz would amplify noise as a wheel lifts off.
        contact_mu = self.es[:, 28:32]
        fz = self.es[:, 44:48]
        right, left = fz[:, ::2], fz[:, 1::2]
        self.lltr = (right - left) / (right + left).clamp_min(1e-6)
        mu = self.p_tyre[:, 2:3]
        if self.adversary is not None and self.adversary.parameters is not None:
            mu_l, mu_r = self.adversary.parameters[:, :2].unbind(1)
            mu = mu + torch.stack((mu_r, mu_l, mu_r, mu_l), dim=1)
        self.utilization = torch.where(fz > 0, contact_mu / mu.clamp_min(1e-6), 0.)

    def obs(self):
        x, y, yaw = self.s[:, :3].unbind(1)
        ref = self.get_trajectory_reference_multi(x, self.preview)
        self.reference = torch.stack((ref["y"], ref["psi"]), dim=2)
        lateral = y - self.reference[:, 0, 0]
        angle = yaw - self.reference[:, 0, 1]
        heading = torch.atan2(angle.sin(), angle.cos())
        self.progress = (x / self.road_end_x).clamp(0, 1)
        self._tyre_diagnostics()
        # Errors, three (y, yaw) previews, velocities, speed/beta, applied command,
        # body heave/roll/pitch and rates, two load transfers, world X/Y.
        self.recent_obs = torch.cat((
            lateral[:, None], heading[:, None], self.reference[:, 1:].flatten(1),
            self.s[:, 3:6], self.es[:, 6:8], self.u, self.s[:, 6:12], self.lltr, self.s[:, :2],
        ), dim=1)
        self.valid = torch.isfinite(self.s).all(1) & torch.isfinite(self.es).all(1)
        failed = (
            ~self.valid | (lateral.abs() > self.lateral_limit) | (heading.abs() > self.heading_limit)
            | (self.s[:, 7:9].abs() > .8).any(1) | ((self.step_count > 100) & (self.es[:, 6] < 10))
        )
        finish = self.road_end_x - self.finish_margin
        success = ~failed & (x >= finish) & (self.u[:, 0].abs() < .035)
        timeout = ~failed & ~success & ((x >= finish + .3) | (self.step_count >= self.max_steps))
        self.is_done = failed.byte() + 2 * success.byte() + 3 * timeout.byte()
        obs = self.recent_obs / self.obs_scale
        if self.obs_noise is not None:
            obs = obs * (1 + (2 * torch.rand_like(obs) - 1) * self.obs_noise)
        return torch.where(self.valid[:, None], obs, 0.)

    def tracking_rewards(self):
        # Use the actual step displacement. Absolute X is also randomized on reset.
        dx = self.s[:, 0] - self.prev_x
        lateral, heading = self.recent_obs[:, :2].unbind(1)
        speed_error = self.es[:, 6] - self.target_speed
        weights = self.reward_weights
        return {
            "progress": 1.5 * (dx / (self.target_speed * self.dt)).clamp(-1, 1),
            "lateral": -weights.lateral * lateral.square(),
            "heading": -weights.heading * (heading / 0.25).square(),
            "speed": -0.5 * (speed_error / 5.).clamp(-3, 3).square(),
        }

    def stability_rewards(self):
        # Low utilization is normal on a straight. Only penalize the upper end.
        transfer = self.lltr.abs().amax(1)
        return {
            "sideslip": -self.reward_weights.sideslip * (self.es[:, 7] / 0.15).clamp(-3, 3).square(),
            "load_transfer": -((transfer - 0.60).relu() / 0.40).square(),
            "tyre_utilization": -0.20 * ((self.utilization - 0.90).relu() / 0.10).square().mean(1),
        }

    def settling_rewards(self):
        # Leave steering free through the last transition, then ramp up to the finish.
        start = self.transitions[-1][1]
        finish = self.road_end_x - self.finish_margin
        fraction = ((self.s[:, 0] - start) / (finish - start)).clamp(0, 1)
        weights = self.reward_weights
        return {
            "yaw_rate": -weights.settle_yaw_rate * fraction * (self.s[:, 5] / 0.30).clamp(-3, 3).square(),
            "steer": -weights.settle_steer * fraction * (self.u[:, 0] / 0.10).square(),
        }

    def reward(self):
        total, self.reward_components = combine_rewards(
            self.is_done == 1, self.failure_cost,
            tracking=self.tracking_rewards(),
            stability=self.stability_rewards(),
            settling=self.settling_rewards(),
            ride=ride_rewards(self.s, self.es, self.p_body[:, 4]),
            control=control_rewards(self.u / self.action_scale, self.prev_action / self.action_scale),
            terminal={"success": self.success_bonus * (self.is_done == 2)},
        )
        return total

    def done(self):
        return self.is_done

    def info(self):
        return {
            "time_outs": self.is_done == 3, "success": self.is_done == 2,
            "lateral_error": self.recent_obs[:, 0].abs(), "heading_error": self.recent_obs[:, 1].abs(),
            "speed": self.es[:, 6], "progress": self.progress,
            **{f"reward_{key}": value for key, value in self.reward_components.items()},
        }

    def tracking_signals(self):
        return torch.cat((
            self.reference[:, 0], self.recent_obs[:, :2], self.progress[:, None], self.lltr, self.utilization,
            (self.is_done[:, None] == 2), (self.is_done[:, None] == 1), (self.is_done[:, None] == 3),
        ), dim=1)

    def rollout_signals(self):
        return {
            **super().rollout_signals(),
            "tracking": (self.tracking_columns, self.tracking_signals()),
            "rewards": reward_signals(self),
        }

    def reset_state(self):
        if self.initial_state is not None:
            return super().reset_state()
        planar = self.p_body.new_zeros(self.n, 6)
        planar[:, 3] = self.target_speed
        if self.train:
            planar[:, :4] += torch.randn_like(planar[:, :4]) * self._tensor(self.start_std)
        state = self.make_initial_state(planar)
        if self.train:
            state[:, 7:9] = (torch.rand_like(state[:, 7:9]) - .5) * self._tensor(self.angle_range)
        return state

    def reset(self):
        self.reward_components = {}
        obs = super().reset()
        self.last_steer = self.u[:, 0].clone()
        self.filtered_steer = self.last_steer.clone()
        self.prev_x = self.s[:, 0]
        self.prev_action = self.u
        return obs

    def reset_done_envs(self):
        mask = self.is_done.bool()
        count = int(mask.sum().item())
        if not count:
            return self.current_obs
        self.randomize(mask)
        if self.adversary is not None:
            self.adversary.reset(mask)
        if self.disturbance is not None:
            self.disturbance[mask] = 0
        self.step_count[mask] = 0
        self.s = self.s.clone()
        self.u = self.u.clone()
        self.u[mask] = 0
        if self.initial_state is not None:
            self.s[mask] = self.make_initial_state(self.initial_state, mask)
        elif self.train:
            # Sample from the path, keeping starts outside the finish window.
            trajectory = self.perfect_trajectory
            last = int((trajectory["num_steps"] - 1) * (1 - (self.finish_margin + 1.) / self.road_end_x))
            index = torch.randint(last + 1, (count,), device=self.device)
            planar = trajectory["states"][index, :6]
            planar[:, :4] += torch.randn_like(planar[:, :4]) * self.reset_state_std
            planar[:, 0].clamp_(0, self.road_end_x - self.finish_margin - .1)
            state = self.make_initial_state(planar, mask)
            state[:, 7:9] = .003 * (torch.rand_like(state[:, 7:9]) - .5)
            self.s[mask] = state
            command = trajectory["actions"][index]
            command[:, :5] += torch.randn_like(command[:, :5]) * self.reset_action_std
            self.u[mask] = command.clamp(-self.action_scale, self.action_scale)
        else:
            self.s[mask] = self.reset_state()[mask]
        self.last_steer[mask] = self.u[mask, 0]
        self.filtered_steer[mask] = self.u[mask, 0]
        self.dynamics = self.make_dynamics()
        self.es = torch.where(mask[:, None], self.dynamics.compute_extended_state(self.s), self.es)
        reset_obs = self.obs()
        self.current_obs = torch.where(mask[:, None], reset_obs, self.current_obs)
        self.prev_x = torch.where(mask, self.s[:, 0], self.prev_x)
        self.prev_action = torch.where(mask[:, None], self.u, self.prev_action)
        return self.current_obs

    def step(self, action, *, auto_reset=True, **kwargs):
        if auto_reset:
            self.reset_done_envs()
        command = self._tensor(action).clone()
        if command.shape != (self.n, self.num_actions) or not torch.isfinite(command).all():
            raise ValueError(f"Expected finite physical commands of shape ({self.n}, {self.num_actions})")
        steer = command[:, 0].clamp(-self.steer_limit, self.steer_limit)
        limited = self.last_steer + (steer - self.last_steer).clamp(-self.steer_step, self.steer_step)
        command[:, 0] = torch.lerp(self.filtered_steer, limited, self.steer_alpha)
        self.prev_x = self.s[:, 0]
        self.prev_action = self.u
        result = super().step(command, **kwargs)
        self.last_steer = limited.detach()
        self.filtered_steer = command[:, 0].detach().clone()
        return result
