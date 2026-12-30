"""Checkpoint metadata and atomic writes for the vehicle policies."""

import tempfile
from pathlib import Path

import torch


def env_metadata(args, env):
    solver = getattr(env, "solver", None)
    return {
        "task": args.env,
        "vehicle_model": getattr(env, "vehicle_model", getattr(args, "vehicle_model", None)),
        "car_preset": getattr(env, "preset_name", args.car_preset),
        "solver": solver,
        "rk4_substeps": getattr(env, "rk4_substeps", None) if solver == "rk4" else None,
        "dt": getattr(env, "dt", None),
        # Uniform subdivisions are already described by dt and rk4_substeps.
        **({"integration_dt": env.integration_dt}
           if solver == "rk4" and getattr(env, "integration_dt", None) is not None
           and abs(env.integration_dt * env.rk4_substeps - env.dt) > 1e-12 else {}),
        "observation_size": env.num_states,
        **({"tracking": env.tracking_config} if hasattr(env, "tracking_config") else {}),
        "action_size": env.num_actions,
        "action_scale": torch.as_tensor(env.action_scale).tolist(),
    }


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
