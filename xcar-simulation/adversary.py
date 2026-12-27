"""Physical disturbance channels for vectorized 14-DOF vehicle simulation."""

import math
import warnings

import torch

from rollout_recording import ACTION_COLUMNS


CHANNELS = {
    "a": ("fy_ext_n", "mz_ext_nm", "mx_ext_nm", "my_ext_nm"),
    "b": ("delta_mu_l", "delta_mu_r", "delta_bx_ratio", "delta_by_ratio",
          "delta_height_m", "delta_sprung_mass_kg"),
    "c": tuple(f"delta_{name}" for name in ACTION_COLUMNS),
}
COLUMNS = tuple(name for names in CHANNELS.values() for name in names)
HEIGHT_MASS = slice(8, 10)


class VehicleAdversary:
    """Apply masked, strength-modulated disturbances once per control step."""

    def __init__(self, env, groups, config):
        self.sampling = config["strength_sampling"]
        if self.sampling not in ("episode", "step", "none"):
            raise ValueError("strength_sampling must be episode, step or none")
        selected = set() if groups == "none" else set(groups)
        if not selected.issubset(CHANNELS):
            raise ValueError(f"Invalid disturbance groups: {groups}")
        limits = []
        times = []
        active = []
        for group, names in CHANNELS.items():
            scale = config["abc_scale"][group]
            if not 0 <= scale <= 1:
                raise ValueError(f"adversary.abc_scale.{group} must be in [0, 1]")
            if selected != CHANNELS.keys():
                scale = 1.0
            bounds = [config["limits"][group][name] for name in names]
            tau = [config["tau"][group][name] for name in names]
            if any(not math.isfinite(v) or v < 0 for v in (*bounds, *tau)):
                raise ValueError(f"Group {group} requires finite nonnegative bounds and time constants")
            times.extend(tau)
            if group not in selected:
                limits.extend([0.0] * len(names))
                continue
            effective = {name: value * scale for name, value in zip(names, bounds)}
            limits.extend(effective.values())
            if any(effective.values()):
                active.append(group)
                if group == "b":
                    self._validate_parameters(env, effective)
            else:
                warnings.warn(f"RARL group {group} has zero effective limits. Check algorithm.adversary "
                              "in rarl.yaml to enable physical disturbances.", stacklevel=2)

        self.groups = "".join(active)
        self.limits = env.p_body.new_tensor(limits)
        self.tau = env.p_body.new_tensor(times)
        self.alpha = env.dt / (self.tau + env.dt)
        if not (torch.isfinite(self.limits).all() & torch.isfinite(self.alpha).all() & (self.alpha > 0).all()):
            raise ValueError("Adversary bounds or filter coefficients exceed the simulation dtype")
        self.mask = self.limits > 0
        # Only the first action after a reset may choose a held parameter.
        self.step_mask = None
        if config["hold_height_mass"] and "b" in active:
            self.alpha[HEIGHT_MASS] = 0
            self.step_mask = self.mask.expand(env.n, -1).clone()

        self.strength = env.p_body.new_zeros((env.n, 1))
        self.raw = env.p_body.new_zeros((env.n, len(COLUMNS)))
        self.physical = torch.zeros_like(self.raw)
        self.protagonist = env.p_body.new_zeros((env.n, env.num_actions))
        self.size = len(COLUMNS)

    @staticmethod
    def _validate_parameters(env, bounds):
        chassis = env.chassis
        sprung_mass = env.p_body[:, 2] - chassis["unsprung_mass"].sum(dim=1)
        heights = torch.stack((env.p_body[:, 3], chassis["roll_height"], chassis["pitch_height"]))
        min_height, min_mass, min_mu = torch.stack((heights.min(), sprung_mass.min(), env.p_tyre[:, 2].min())).tolist()
        if "D" in env.randomize_param:
            min_mu = min(min_mu, env.randomize_param["D"][0])
        maxima = {
            "delta_mu_l": min_mu, "delta_mu_r": min_mu,
            "delta_bx_ratio": 1.0, "delta_by_ratio": 1.0,
            "delta_height_m": min_height, "delta_sprung_mass_kg": min_mass,
        }
        for name, maximum in maxima.items():
            if env.p_body.new_tensor(bounds[name]) >= maximum:
                raise ValueError(f"adversary.limits.b.{name} must be below {maximum:g} for this vehicle/domain")

    def reset(self, mask=None):
        if mask is None:
            mask = slice(None)
        self.physical[mask] = 0
        self.raw[mask] = 0
        self.protagonist[mask] = 0
        if self.step_mask is not None:
            self.step_mask[mask] = self.mask
        if self.groups and self.sampling == "episode":
            self.strength[mask] = torch.rand_like(self.strength[mask])
        elif self.groups and self.sampling == "none":
            self.strength[mask] = 1
        else:
            self.strength[mask] = 0

    def apply(self, command, action, action_scale):
        if action.shape != self.raw.shape:
            raise ValueError(f"Expected adversary actions of shape {tuple(self.raw.shape)}")
        if not (torch.isfinite(command).all() & torch.isfinite(action).all()):
            raise ValueError("Protagonist and adversary actions must be finite")
        if self.groups and self.sampling == "step":
            self.strength.uniform_()
        self.protagonist = command.clone()
        self.raw = action.clamp(-1, 1).masked_fill(~self.mask, 0)
        target = (self.strength * self.limits) * self.raw
        filtered = (1 - self.alpha) * self.physical + self.alpha * target
        if self.step_mask is not None:
            # The first policy output is available after reset and before the first RK stage.
            first = self.step_mask[:, HEIGHT_MASS]
            filtered[:, HEIGHT_MASS] = torch.where(first, target[:, HEIGHT_MASS], self.physical[:, HEIGHT_MASS])
            self.step_mask[:, HEIGHT_MASS] = False
        # All integration stages for this control step share the same disturbance.
        self.physical = filtered.clamp(-self.limits, self.limits)
        return (self.protagonist + self.physical[:, 10:19]).clamp(-action_scale, action_scale)

    @property
    def loads(self):
        return self.physical[:, :4] if "a" in self.groups else None

    @property
    def parameters(self):
        return self.physical[:, 4:10] if "b" in self.groups else None

    def resolved_parameters(self):
        """Record the effective physical bounds and coefficients in channel order."""
        return {
            "d_max": dict(zip(COLUMNS, self.limits.tolist())),
            "alpha": dict(zip(COLUMNS, self.alpha.tolist())),
        }

    def signals(self):
        return {
            "protagonist": (tuple(f"pro_{name}" for name in ACTION_COLUMNS), self.protagonist),
            "adversary_raw": (tuple(f"raw_{name}" for name in COLUMNS), self.raw),
            "adversary": (("k", *COLUMNS), torch.cat((self.strength, self.physical), dim=1)),
        }
