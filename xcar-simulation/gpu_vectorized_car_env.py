import csv
import os
import random
import time
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

try:
    from gymnasium.spaces import Box
except ImportError:
    from gym.spaces import Box

from IWDCarDynamics import IWDCarDynamics
from vehicle_parameters import BODY_KEYS, TYRE_KEYS, chassis_tensors, load_preset


class GPUVectorizedCarEnv:
    """Batched car simulation with planar and 14-DOF dynamics.

    The 14-DOF action is axle steer in radians, four signed wheel torques in
    N m, and four signed suspension forces in N, ordered FR, FL, RR, RL.
    """

    reward_on_eval = False

    def __init__(
        self,
        preset_name,
        n,
        dt=0.01,
        solver=None,
        device="cuda:0",
        drivetrain="iwd",
        disturbance_param=None,
        randomize_param=None,
        random_seed=None,
        initial_state=None,
        *,
        vehicle_model="planar",
        preset_config=None,
        rk4_substeps=None,
        integration_dt=None,
        road_z=None,
        road_z_dot=None,
        dtype=torch.float32,
        **kwargs,
    ):
        if random_seed is not None:
            torch.manual_seed(random_seed)
            torch.cuda.manual_seed_all(random_seed)
            np.random.seed(random_seed)
            random.seed(random_seed)
        if vehicle_model not in ("planar", "14dof"):
            raise ValueError("vehicle_model must be 'planar' or '14dof'")
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be a positive integer")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if rk4_substeps is not None and (type(rk4_substeps) is not int or rk4_substeps < 1):
            raise ValueError("rk4_substeps must be a positive integer")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError("dtype must be floating point")

        self.preset_name = preset_name
        self.n = n
        self.dt = dt
        self.device = torch.device(device)
        self.dtype = dtype
        self.vehicle_model = vehicle_model
        self.is_14dof = vehicle_model == "14dof"
        self.dynamics_state_dim = 24 if self.is_14dof else 6
        self.solver = solver if solver is not None else ("rk4" if self.is_14dof else "euler")
        self.control_dt = dt
        self.integration_dt = None
        self.integration_steps = ()
        if integration_dt is not None:
            if not self.is_14dof or self.solver != "rk4":
                raise ValueError("integration_dt requires the 14-DOF RK4 solver")
            if rk4_substeps is not None:
                raise ValueError("Set either integration_dt or rk4_substeps")
            if not np.isfinite(integration_dt) or not 0 < integration_dt <= dt:
                raise ValueError("integration_dt must be positive and no larger than control_dt")
        if self.is_14dof and self.solver == "rk4":
            # Keep control boundaries exact even when the nominal step does not divide dt.
            h = float(integration_dt) if integration_dt is not None else dt / (rk4_substeps or 2)
            count = max(1, int(np.ceil(dt / h - 1e-12)))
            self.integration_dt = h
            self.integration_steps = (h,) * (count - 1) + (dt - (count - 1) * h,)
        self.rk4_substeps = len(self.integration_steps) or rk4_substeps or 2
        self.num_states = self.dynamics_state_dim
        space_dtype = np.float64 if dtype == torch.float64 else np.float32
        self.box_class = Box
        if not self.is_14dof:
            try:
                from gym.spaces import Box as GymBox
            except ImportError:
                pass
            else:
                self.box_class = GymBox
        self.observation_space = self.box_class(
            low=-np.inf, high=np.inf, shape=(self.num_states,), dtype=space_dtype,
        )
        self.state_space = self.observation_space
        self.drivetrain = drivetrain

        self.preset_data = preset = load_preset(preset_name, preset_config, self.is_14dof)
        params = preset["parameters"]
        body = [params[key] for key in BODY_KEYS]
        self.p_body = self._tensor([*body, params.get("rF", 0.0)]).expand(n, -1).clone()
        self.p_tyre = self._tensor([params[key] for key in TYRE_KEYS]).expand(n, -1).clone()
        if not (torch.isfinite(self.p_body).all() & torch.isfinite(self.p_tyre).all()):
            raise ValueError(f"Preset {preset_name!r} exceeds the simulation dtype")

        if self.is_14dof:
            from rollout_recording import RolloutRecorder

            self.chassis = chassis_tensors(preset["chassis"], self.p_body)
            limits = preset["actuators"]
            scale = np.array(
                [limits["max_steer"], *([limits["max_torque"]] * 4), *([limits["max_f_act"]] * 4)],
                dtype=space_dtype,
            )
            if not np.all(np.isfinite(scale) & (scale > 0)):
                raise ValueError(f"Preset {preset_name!r} actuator limits must be positive and finite")
            self.num_actions = 9
            self.action_scale = self._tensor(scale)
            self.action_space = self.box_class(low=-scale, high=scale, dtype=space_dtype)
            self.road_z = self._road_tensor(road_z, "road_z")
            self.road_z_dot = self._road_tensor(road_z_dot, "road_z_dot")
            self.rollout_recorder = RolloutRecorder(preset_name, dt)
        elif drivetrain == "4wd":
            self.num_actions = 2
            self.action_space = self.box_class(
                low=np.array([-0.45, 0.], dtype=space_dtype),
                high=np.array([0.45, 7.], dtype=space_dtype),
                dtype=space_dtype,
            )
        elif drivetrain == "2iwd":
            self.num_actions = 3
            self.action_space = self.box_class(
                low=np.array([-0.45, 0., 0.], dtype=space_dtype),
                high=np.array([0.45, 7., 7.], dtype=space_dtype),
                dtype=space_dtype,
            )
        elif drivetrain == "iwd":
            self.num_actions = 5
            self.action_space = self.box_class(
                low=np.array([-0.45, 0., 0., 0., 0.], dtype=space_dtype),
                high=np.array([0.45, 7., 7., 7., 7.], dtype=space_dtype),
                dtype=space_dtype,
            )
        else:
            raise ValueError(f"Unknown planar drivetrain {drivetrain!r}")

        self.randomize_param = randomize_param or {}
        self.initial_state = self._tensor(initial_state).clone() if initial_state is not None else None
        planar_state = self.initial_state if self.initial_state is not None else self.p_body.new_zeros((n, 6))
        self.s = self.make_initial_state(planar_state)
        self.current_obs = None
        self.dynamics = None
        self.adversary = None
        self.disturbance_param = disturbance_param
        self.disturbance = self.p_body.new_zeros((n, 8)) if disturbance_param is not None else None
        self.step_count = torch.zeros(self.n, dtype=torch.int64, device=self.device)
        self.total_step_count = 0
        self.saved_data = []
        self.train = kwargs.get("train", False)

    def _tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def _road_tensor(self, value, name):
        if value is None:
            return None
        road = self._tensor(value)
        if road.shape == (4,):
            return road.expand(self.n, -1)
        if road.shape != (self.n, 4):
            raise ValueError(f"{name} must have shape ({self.n}, 4) or (4,)")
        return road

    def cast_action(self, u):
        if self.is_14dof or self.drivetrain == "iwd":
            return u
        if self.drivetrain == "4wd":
            return u[:, [0, 1, 1, 1, 1]]
        return u[:, [0, 1, 1, 2, 2]]

    def make_initial_state(self, planar_state, env_mask=None):
        """Lift planar states from a flat-road equilibrium, with rolling wheels.

        With a mask, input rows can be supplied for either the whole batch or
        just the selected environments. A single state can be broadcast.
        """
        p_body = self.p_body
        if env_mask is not None:
            env_mask = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool)
            if env_mask.shape != (self.n,):
                raise ValueError(f"env_mask must have shape ({self.n},)")
            p_body = p_body[env_mask]
        state = self._tensor(planar_state)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim != 2 or state.shape[1] not in (6, self.dynamics_state_dim):
            expected = "6 or 24" if self.is_14dof else "6"
            raise ValueError(f"State must have {expected} columns")
        if env_mask is not None and state.shape[0] == self.n:
            state = state[env_mask]
        if state.shape[0] == 1:
            state = state.expand(p_body.shape[0], -1)
        if state.shape[0] != p_body.shape[0]:
            raise ValueError(f"Expected {p_body.shape[0]} state rows, got {state.shape[0]}")
        if state.shape[1] == self.dynamics_state_dim:
            return state.clone()

        front_track = self.chassis["front_track"]
        rear_track = self.chassis["rear_track"]
        if env_mask is not None:
            front_track = front_track[env_mask]
            rear_track = rear_track[env_mask]
        corner_y = torch.stack((-front_track, front_track, -rear_track, rear_track), dim=1) / 2
        yaw, vx_world, vy_world, yaw_rate = state[:, 2:6].unbind(1)
        vx_body = torch.cos(yaw) * vx_world + torch.sin(yaw) * vy_world
        vx_corner = vx_body[:, None] - corner_y * yaw_rate[:, None]
        omega = vx_corner / p_body[:, 7:8]
        vertical_state = state.new_zeros((state.shape[0], 14))
        return torch.cat((state, vertical_state, omega), dim=1)

    def reset_state(self):
        """Build the state after parameter randomization on a full reset."""
        state = self.initial_state if self.initial_state is not None else self.p_body.new_zeros((self.n, 6))
        return self.make_initial_state(state)

    def randomize_item_(self, env_mask, override, key, target):
        if key in override:
            target[env_mask] = self._tensor(override[key])
        elif key in self.randomize_param:
            lo, hi = self.randomize_param[key]
            num = int(torch.sum(env_mask).item())
            target[env_mask] = lo + (hi - lo) * torch.rand(num, device=self.device, dtype=self.dtype)

    def randomize_items_(self, env_mask, override):
        rand_item_ = lambda key, target: self.randomize_item_(env_mask, override, key, target)
        rand_item_("B", self.p_tyre[:, 0])
        rand_item_("C", self.p_tyre[:, 1])
        rand_item_("D", self.p_tyre[:, 2])

    def randomize(self, env_mask=None, override=None):
        if env_mask is None:
            env_mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        self.randomize_items_(env_mask, override or {})

    def obs(self):
        return self.s

    def reward(self):
        return self.p_body.new_zeros(self.n)

    def done(self):
        return self.p_body.new_zeros(self.n)

    def info(self):
        return {}

    def get_number_of_agents(self):
        return self.n

    def configure_adversary(self, groups, config):
        from adversary import VehicleAdversary

        if not self.is_14dof:
            raise ValueError("Vehicle disturbances require the 14-DOF model")
        self.adversary = VehicleAdversary(self, groups, config)

    def make_dynamics(self, *, road_z=None, road_z_dot=None):
        """Build the dynamics for the current action without updating noise."""
        if self.is_14dof:
            road_z = self.road_z if road_z is None else self._road_tensor(road_z, "road_z")
            road_z_dot = self.road_z_dot if road_z_dot is None else self._road_tensor(road_z_dot, "road_z_dot")
            return IWDCarDynamics(
                self.u, self.p_body, self.p_tyre, disturbance=self.disturbance,
                external_loads=self.adversary.loads if self.adversary is not None else None,
                parameter_offsets=self.adversary.parameters if self.adversary is not None else None,
                drivetrain=self.drivetrain, chassis=self.chassis, road_z=road_z, road_z_dot=road_z_dot,
            )
        return IWDCarDynamics(self.cast_action(self.u), self.p_body, self.p_tyre, disturbance=self.disturbance)

    def disturbed_dynamics(self, **kwargs):
        a, w = self.disturbance_param
        self.disturbance = a * self.disturbance + w * torch.randn_like(self.disturbance)
        return self.make_dynamics(**kwargs)

    def reset(self):
        self.randomize()
        if self.adversary is not None:
            self.adversary.reset()
        self.s = self.reset_state()
        self.u = self.s.new_zeros((self.n, self.num_actions))
        if self.disturbance is not None:
            self.disturbance = torch.zeros_like(self.disturbance)
        self.dynamics = self.make_dynamics()
        self.es = self.dynamics.compute_extended_state(self.s)
        self.step_count = torch.zeros(self.n, dtype=torch.int64, device=self.device)
        self.total_step_count = 0
        self.saved_data = []
        if self.is_14dof:
            self.rollout_recorder.clear()
        obs = self.obs()
        self.current_obs = obs
        return obs

    def _integrate(self):
        s = self.s
        t = s.new_zeros(())
        if self.solver == "euler":
            return s + self.dt * self.dynamics(t, s)
        if self.is_14dof and self.solver == "rk4":
            for h in self.integration_steps:
                k1 = self.dynamics(t, s)
                k2 = self.dynamics(t + h / 2, s + (h / 2) * k1)
                k3 = self.dynamics(t + h / 2, s + (h / 2) * k2)
                k4 = self.dynamics(t + h, s + h * k3)
                s = s + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
                t = t + h
            return s
        from torchdiffeq import odeint_adjoint

        return odeint_adjoint(self.dynamics, s, s.new_tensor([0.0, self.dt]), method=self.solver)[1]

    def step(self, u, override_s=None, *, road_z=None, road_z_dot=None, adversary_action=None):
        u = self._tensor(u)
        if self.is_14dof:
            if u.shape != (self.n, self.num_actions):
                raise ValueError(f"Physical actions must have shape ({self.n}, {self.num_actions})")
            if self.adversary is None:
                if not torch.isfinite(u).all():
                    raise ValueError("Physical actions must be finite")
                u = u.clamp(-self.action_scale, self.action_scale)
            else:
                if adversary_action is None:
                    adversary_action = torch.zeros_like(self.adversary.raw)
                u = self.adversary.apply(u, self._tensor(adversary_action), self.action_scale)
        if self.adversary is None and adversary_action is not None:
            raise ValueError("Configure a vehicle adversary before supplying adversary actions")
        state = None if override_s is None else self.make_initial_state(override_s)
        self.u = u
        make_dynamics = self.make_dynamics if self.disturbance is None else self.disturbed_dynamics
        self.dynamics = make_dynamics(road_z=road_z, road_z_dot=road_z_dot)
        self.s = self._integrate() if state is None else state
        self.es = self.dynamics.compute_extended_state(self.s)
        self.step_count += 1
        self.total_step_count += 1
        obs = self.obs()
        if self.train or self.reward_on_eval:
            reward = self.reward()
        else:
            reward = self.s.new_zeros(self.n)
        done = self.done()
        info = self.info()
        self.current_obs = obs
        if not self.is_14dof and torch.all(done) and self.saved_data:
            basename = time.strftime("%Y%m%d-%H%M%S")
            Path("data").mkdir(parents=True, exist_ok=True)
            with open(os.path.join("data", basename + ".csv"), 'w') as f:
                writer = csv.writer(f, delimiter=',')
                for i in range(len(self.saved_data)):
                    s = self.saved_data[i][0]
                    u = self.cast_action(self.saved_data[i][1].unsqueeze(0)).squeeze(0)
                    es = self.saved_data[i][2]
                    x, y, psi = s[0].item(), s[1].item(), s[2].item()
                    x_dot, y_dot, psi_dot = s[3].item(), s[4].item(), s[5].item()
                    delta, omega_fr, omega_fl, omega_rr, omega_rl = u[0].item(), u[1].item(), u[2].item(), u[3].item(), u[4].item()
                    r = es[2].item()
                    beta = es[7].item()
                    v = es[6].item()
                    writer.writerow([x, y, psi, x_dot, y_dot, psi_dot, delta, omega_fr, omega_fl, omega_rr, omega_rl, r, beta, v])
            torch.save(self.saved_data, os.path.join("data", basename + ".pth"))
            print("Total steps:", self.total_step_count)
            exit(0)
        return obs, reward, done, info

    def rollout_signals(self):
        return self.adversary.signals() if self.adversary is not None else {}

    def render(self, **kwargs):
        """Save rollout data to emulate rendering."""
        if self.is_14dof:
            self.rollout_recorder.append(
                self.s[0], self.u[0], self.es[0], self.current_obs[0], step=int(self.step_count[0]),
                extra=self.rollout_signals(),
            )
        else:
            self.saved_data.append((self.s[0, :].cpu(), self.u[0, :].cpu(), self.es[0, :].cpu(), self.current_obs[0, :].cpu()))

    def save_rollout(self, output_dir="data"):
        """Save a recorded 14-DOF rollout to PTH and CSV."""
        return self.rollout_recorder.save(output_dir)

    def detach(self):
        """Clear the gradient stored in the current state of the environment."""
        self.s = self.s.detach()
        self.u = self.u.detach()
        self.es = self.es.detach()

if __name__ == "__main__":
    from matplotlib import pyplot as plt

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = GPUVectorizedCarEnv("xcar", 1, device=device, vehicle_model="14dof")
    # Accelerate, steer left and right with active suspension, then brake.
    commands = torch.tensor([
        [0.00, 0.12, 0.12, 0.12, 0.12, 0.0, 0.0, 0.0, 0.0],
        [0.25, 0.10, 0.10, 0.12, 0.12, 1.0, -1.0, 1.0, -1.0],
        [-0.25, 0.08, 0.08, 0.10, 0.10, -1.0, 1.0, -1.0, 1.0],
        [0.00, -0.10, -0.10, -0.10, -0.10, 0.0, 0.0, 0.0, 0.0],
    ], device=env.device, dtype=env.dtype)
    states = [env.reset()[0]]
    for action in commands:
        for _ in range(50):
            obs, _, _, _ = env.step(action[None, :])
            states.append(obs[0])
    states = torch.stack(states).cpu().numpy()
    time_s = np.arange(len(states)) * env.dt

    figure, (trajectory, yaw) = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    figure.suptitle("XCar 14-DOF maneuver")
    trajectory.plot(states[:, 0], states[:, 1])
    trajectory.set(xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    yaw.plot(time_s, states[:, 2])
    yaw.set(xlabel="Time (s)", ylabel="Yaw (rad)")
    figure.savefig("14dof_car_demo.png", dpi=160)
