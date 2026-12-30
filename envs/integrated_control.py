"""Shared physical action pipeline and wheel diagnostics for 14-DOF tracking."""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "xcar-simulation"))
from gpu_vectorized_car_env import GPUVectorizedCarEnv


class IntegratedControlEnv(GPUVectorizedCarEnv):
    reward_on_eval = True

    def __init__(self, preset_name, n, device, *, vehicle_model="14dof", **kwargs):
        if vehicle_model != "14dof":
            raise ValueError("Integrated control requires the 14-DOF vehicle model")
        super().__init__(preset_name, n, device=device, vehicle_model=vehicle_model, drivetrain="iwd", **kwargs)
        self.steer_alpha = min(0.5, self.dt / (self.dt + 0.03))
        self.steer_step = 10.5 * self.dt
        self.steer_limit = self.preset_data["actuators"]["max_steer"]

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

    def reset(self):
        self.reward_components = {}
        obs = super().reset()
        self.last_steer = self.u[:, 0].clone()
        self.filtered_steer = self.last_steer.clone()
        self.prev_xy = self.s[:, :2]
        self.prev_action = self.u
        return obs

    def step(self, action, *, auto_reset=True, **kwargs):
        if auto_reset:
            self.reset_done_envs()
        command = self._tensor(action).clone()
        if command.shape != (self.n, self.num_actions) or not torch.isfinite(command).all():
            raise ValueError(f"Expected finite physical commands of shape ({self.n}, {self.num_actions})")
        steer = command[:, 0].clamp(-self.steer_limit, self.steer_limit)
        limited = self.last_steer + (steer - self.last_steer).clamp(-self.steer_step, self.steer_step)
        command[:, 0] = torch.lerp(self.filtered_steer, limited, self.steer_alpha)
        self.prev_xy = self.s[:, :2]
        self.prev_action = self.u
        result = super().step(command, **kwargs)
        self.last_steer = limited.detach()
        self.filtered_steer = command[:, 0].detach().clone()
        return result
