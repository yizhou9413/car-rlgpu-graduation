"""Weighted, per-environment reward terms shared by the 14-DOF tasks."""

import torch


def ride_rewards(state, diagnostics, gravity):
    """Roll and pitch in radians, sprung-mass vertical acceleration in g."""
    return {
        "roll": -0.08 * (state[:, 7] / 0.10).clamp(-3, 3).square(),
        "pitch": -0.08 * (state[:, 8] / 0.10).clamp(-3, 3).square(),
        "heave_accel": -0.10 * (diagnostics[:, 59] / gravity).clamp(-3, 3).square(),
    }


def control_rewards(action, previous):
    """Applied commands in fractions of each preset's actuator limits."""
    change = (action - previous).square()
    return {
        "steer_change": -0.10 * change[:, 0],
        "torque_change": -0.05 * change[:, 1:5].mean(1),
        "suspension_change": -0.05 * change[:, 5:9].mean(1),
        "torque_effort": -0.02 * action[:, 1:5].square().mean(1),
        "suspension_effort": -0.04 * action[:, 5:9].square().mean(1),
    }


def combine_rewards(failed, failure_cost, **groups):
    """Flatten weighted groups. A failed row gets only the failure cost, even on NaN."""
    terms = {f"{group}_{name}": value for group, parts in groups.items() for name, value in parts.items()}
    values = torch.stack(tuple(terms.values()), dim=1)
    values = torch.where(failed[:, None], 0., values)
    components = dict(zip(terms, values.unbind(1)))
    components["terminal_failure"] = -failure_cost * failed.to(values.dtype)
    return values.sum(1) + components["terminal_failure"], components


def reward_signals(env):
    """Allow recording the initial state with the same columns as later steps."""
    if not env.reward_components:
        env.reward()
    columns = tuple(f"reward_{name}" for name in env.reward_components)
    values = torch.stack(tuple(env.reward_components.values()), dim=1)
    return columns, values.masked_fill(env.step_count[:, None] == 0, 0.)
