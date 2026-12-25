import math
import os
import sys

import numpy as np
import torch

file_path = os.path.dirname(__file__)
sys.path.append(os.path.join(file_path, "../xcar-simulation"))
from gpu_vectorized_car_env import GPUVectorizedCarEnv


class FixedCircleIWDEnv(GPUVectorizedCarEnv):
    """Counterclockwise circling with a target sideslip of -1 rad.

    The 14-DOF observation contains six circle and drift features, the most
    recent nine actuator commands, 18 chassis and wheel states, and a failure flag.
    """

    def __init__(self, preset_name, n, device, vehicle_model="14dof", **kwargs):
        drivetrain = "iwd" if vehicle_model == "14dof" else "2iwd"
        super().__init__(
            preset_name, n, device=device, drivetrain=drivetrain, vehicle_model=vehicle_model, **kwargs
        )
        self.max_steps = 1000
        self.recent_obs = [None, None]  # Most recent first.
        self.is_done = torch.zeros(self.n, dtype=torch.uint8, device=self.device)
        space_dtype = self.observation_space.dtype

        if self.is_14dof:
            # Preserve the circle-radius-to-wheelbase ratio of the 1 m XCar task.
            wheelbase = self.p_body[0, :2].sum()
            self.radius = (wheelbase / 0.35).item()
            self.rollout_recorder.metadata["reference_radius_m"] = float(self.radius)
            self.speed_scale = math.sqrt(self.radius)  # Keep v²/r comparable across presets.
            self.yaw_rate_scale = self.speed_scale / self.radius
            self.vertical_position_scale = 0.05 * wheelbase.item()
            self.vertical_speed_scale = 0.2 * self.speed_scale
            self.attitude_scale = 0.25  # rad
            self.num_states = 7 + self.num_actions + (self.dynamics_state_dim - 6)
        else:
            self.radius = 1.0
            self.num_states = 10
            self.action_space = self.box_class(
                low=np.array([-0.46, 1.0, 1.0], dtype=space_dtype),
                high=np.array([0.46, 7.0, 7.0], dtype=space_dtype),
                dtype=space_dtype,
            )

        self.observation_space = self.box_class(
            low=-np.inf, high=np.inf, shape=(self.num_states,), dtype=space_dtype
        )
        self.state_space = self.observation_space

    def obs(self):
        x, y, _, xd, yd, _ = self.s[:, :6].unbind(1)
        center_dist = torch.hypot(x, y - self.radius)
        tangent_dir = torch.atan2(y - self.radius, x) + torch.pi / 2
        dir_diff = tangent_dir - torch.atan2(yd, xd)
        dir_diff = torch.atan2(torch.sin(dir_diff), torch.cos(dir_diff))

        r = self.es[:, 2]
        beta = self.es[:, 7]
        v = self.es[:, 6]
        vfx = self.es[:, 8:10].mean(1)
        if self.is_14dof:
            # Velocity direction is unreliable while the vehicle is nearly stationary.
            moving = v >= 0.2 * self.speed_scale
            dir_diff = torch.where(moving, dir_diff, 0.0)
            beta = torch.where(moving, beta, 0.0)
        failed = (dir_diff.abs() > 0.7) | ((center_dist - self.radius).abs() > 0.5 * self.radius)
        timed_out = self.step_count >= self.max_steps

        if self.is_14dof:
            task_features = torch.stack((
                center_dist / self.radius, dir_diff, r / self.yaw_rate_scale,
                beta, v / self.speed_scale, vfx / self.speed_scale,
            ), dim=1)
            observation = torch.cat((
                task_features, self.u / self.action_scale, self._chassis_observation(),
            ), dim=1)
            finite = torch.isfinite(observation).all(1)
            # The front slip and sprung heave acceleration also enter the reward.
            finite &= torch.isfinite(self.es[:, 16:18]).all(1) & torch.isfinite(self.es[:, 59])
            failed |= ~finite
            timed_out &= ~failed
            self.is_done = failed.to(torch.uint8) + 2 * timed_out.to(torch.uint8)
            observation = torch.nan_to_num(observation, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            timed_out &= torch.bernoulli(0.002 * torch.ones_like(self.step_count)).bool()
            self.is_done = self.is_done.masked_fill(failed, 1).masked_fill(timed_out, 2)
            task_features = torch.stack((center_dist, dir_diff, r, beta, v, vfx), dim=1)
            observation = torch.cat((task_features, self.u), dim=1)

        observation = torch.cat((observation, failed[:, None].to(observation.dtype)), dim=1)
        self.recent_obs = [observation, self.recent_obs[0]]
        return observation

    def _chassis_observation(self):
        # Chassis states are heave, roll, pitch, their rates, wheel heave, its
        # rate, and wheel angular speed. Report angular speeds as tread speeds.
        z, attitude, z_rate, attitude_rate, zu, zu_rate, omega = self.s[:, 6:].split(
            (1, 2, 1, 2, 4, 4, 4), dim=1
        )
        wheel_radius = self.p_body[:, 7:8]
        wheel_radius = torch.where(wheel_radius > 0, wheel_radius, self.chassis.wheel_radius)
        return torch.cat((
            z / self.vertical_position_scale, attitude / self.attitude_scale,
            z_rate / self.vertical_speed_scale, attitude_rate / self.yaw_rate_scale,
            zu / self.vertical_position_scale, zu_rate / self.vertical_speed_scale,
            omega * wheel_radius / self.speed_scale,
        ), dim=1)

    def reward(self):
        obs, last_obs = self.recent_obs
        center_dist, dir_diff, _, beta, speed, vfx = obs[:, :6].unbind(1)
        failed = obs[:, -1]
        actions = obs[:, 6:6 + self.num_actions]
        action_change = actions - last_obs[:, 6:6 + self.num_actions]

        if self.is_14dof:
            radius_error = (center_dist - 1.0).clamp(-10.0, 10.0)
            smoothness = (
                action_change[:, 0].square()
                + action_change[:, 1:5].square().mean(1)
                + action_change[:, 5:9].square().mean(1)
            )
            front_slip = torch.nan_to_num(self.es[:, 16:18]).clamp(-5.0, 5.0)
            slip_cost = front_slip.square().mean(1)
            gravity = self.p_body[:, 4]
            heave_accel = torch.nan_to_num(self.es[:, 59] / gravity).clamp(-5.0, 5.0)
            chassis_obs = obs[:, 6 + self.num_actions:-1]
            attitude = chassis_obs[:, 1:3].clamp(-5.0, 5.0)
            comfort_cost = heave_accel.square() + attitude.square().mean(1)
            suspension_effort = actions[:, 5:9].square().mean(1)
        else:
            radius_error = center_dist - self.radius
            smoothness = action_change[:, 0].square() + 0.01 * action_change[:, 1:].square().sum(1)
            slip_cost = (vfx - actions[:, 1]).square()
            comfort_cost = 0.0
            suspension_effort = 0.0

        low_speed = 0.5 - speed.clamp(0.0, 0.5)
        return (
            2.0 - 1.4 * (beta + 1.0).square() - 2.5 * radius_error.square() - 0.6 * dir_diff.square()
            - 0.02 * smoothness - 0.1 * low_speed - 0.1 * slip_cost - 50.0 * failed
            - 0.005 * comfort_cost - 0.01 * suspension_effort
        )

    def done(self):
        return self.is_done

    def info(self):
        return {"time_outs": self.is_done == 2}

    def reset(self):
        self.recent_obs = [None, None]
        self.is_done = torch.zeros_like(self.is_done)
        obs = super().reset()
        self.recent_obs[1] = obs
        return obs

    def reset_state(self):
        if self.is_14dof:
            return self._reset_14dof_state(self.n)
        return super().reset_state()

    def _reset_14dof_state(self, count, env_mask=None):
        state = self.initial_state
        if state is None:
            state = self._sample_planar_state(count) if self.train else self.p_body.new_zeros((count, 6))
        return self.make_initial_state(state, env_mask=env_mask)

    def _sample_planar_state(self, count):
        x = self.p_body.new_zeros(count)
        y = self.radius * (torch.rand_like(x) - 0.5)
        if self.is_14dof:
            # Moving starts point along the path with the drift angle in body yaw.
            direction = 0.1 * torch.randn_like(x)
            moving = torch.rand_like(x) < 0.2
            beta = (-1.0 + 0.2 * torch.randn_like(x)) * moving
            yaw = direction - beta
            speed = self.speed_scale * (1.0 + torch.rand_like(x)) * moving
            yaw_rate = speed / self.radius
        else:
            yaw = 0.2 * torch.randn_like(x)
            moving = torch.bernoulli(torch.full_like(x, 0.2)).bool()
            yaw_rate = (2.0 * torch.rand_like(x) + 1.0) * moving
            beta = (-0.5 * torch.rand_like(x) - 1.0) * moving
            speed = (torch.rand_like(x) + 1.0) * moving
            direction = beta + yaw
        return torch.stack((x, y, yaw, speed * direction.cos(), speed * direction.sin(), yaw_rate), dim=1)

    def reset_done_envs(self):
        """Reset completed rows and return the next policy observation for 14DOF."""
        done = self.is_done.bool()
        count = done.sum().item()
        if count == 0:
            return self.current_obs if self.is_14dof else None

        self.step_count[done] = 0
        self.u = self.u.masked_fill(done[:, None], 0)
        self.is_done = torch.zeros_like(self.is_done)
        if not self.is_14dof:
            self.s[done] = self._sample_planar_state(count)
            return None

        self.randomize(done)
        if self.disturbance is not None:
            self.disturbance[done] = 0
        self.s = self.s.clone()
        self.s[done] = self._reset_14dof_state(count, env_mask=done)
        self.dynamics = self.make_dynamics()
        reset_es = self.dynamics.compute_extended_state(self.s)
        self.es = torch.where(done[:, None], reset_es, self.es)

        previous_obs = self.recent_obs[1]
        reset_obs = self.obs()
        self.recent_obs[1] = torch.where(done[:, None], reset_obs, previous_obs)
        self.current_obs = reset_obs
        return reset_obs

    def step(self, action, *, auto_reset=True, **kwargs):
        if auto_reset:
            self.reset_done_envs()
        return super().step(action, **kwargs)
