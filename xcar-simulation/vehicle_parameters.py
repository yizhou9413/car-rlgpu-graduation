"""Read vehicle presets once and prepare the named tensors used by the 14-DOF model."""

import math
from copy import deepcopy
from pathlib import Path

import torch
import yaml


BODY_KEYS = ("lF", "lR", "m", "h", "g", "Iz", "T")
TYRE_KEYS = ("B", "C", "D", "E")
ACTUATOR_KEYS = ("max_steer", "max_torque", "max_f_act")
WHEEL_PAIRS = ("unsprung_mass", "spring_rate", "damper_rate", "tyre_vertical_rate", "tyre_vertical_damping")
PAIR_KEYS = (*WHEEL_PAIRS, "anti_roll_rate", "longitudinal_coupling", "lateral_coupling")
SCALAR_KEYS = (
    "front_track", "rear_track", "roll_height", "pitch_height",
    "wheel_inertia", "roll_inertia", "pitch_inertia", "slip_speed", "lateral_slip_speed",
    "load_sensitivity", "air_density", "drag_area", "rolling_resistance", "rolling_speed",
)
NONNEGATIVE = {
    "damper_rate", "tyre_vertical_damping", "anti_roll_rate", "load_sensitivity",
    "air_density", "drag_area", "rolling_resistance", "longitudinal_coupling", "lateral_coupling",
}


def _read_preset(name):
    with Path(__file__).with_name("presets.yaml").open(encoding="utf-8") as stream:
        try:
            presets = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid presets.yaml: {exc}") from exc
    if not isinstance(presets, dict) or name not in presets:
        raise ValueError(f"Unknown vehicle preset {name!r}")
    return presets[name]


def _check_number(key, value, *, signed=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    if not signed:
        if value < 0 or (value == 0 and key not in NONNEGATIVE):
            raise ValueError(f"{key} must be {'nonnegative' if key in NONNEGATIVE else 'positive'}")


def _check_chassis(chassis, mass):
    required = {*SCALAR_KEYS, *PAIR_KEYS, "lateral_tyre"}
    if set(chassis) != required:
        raise ValueError(f"Missing or unknown chassis fields: {sorted(required.symmetric_difference(chassis), key=str)}")
    for key in SCALAR_KEYS:
        _check_number(key, chassis[key])
    for key in PAIR_KEYS:
        pair = chassis[key]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{key} must contain two values")
        for value in pair:
            _check_number(key, value)
    lateral = chassis["lateral_tyre"]
    if lateral is not None:
        if not isinstance(lateral, (list, tuple)) or len(lateral) != 3:
            raise ValueError("lateral_tyre must contain [By, Cy, Ey] or be null")
        for index, value in enumerate(lateral):
            _check_number("lateral_tyre", value, signed=index == 2)
    if mass <= 2 * sum(chassis["unsprung_mass"]):
        raise ValueError("Vehicle mass must exceed the total unsprung mass of all four wheels")


def load_preset(name, saved, is_14dof):
    """Resolve saved experiment data without consulting the current vehicle file."""
    preset = _read_preset(name) if saved is None else deepcopy(saved)
    if not isinstance(preset, dict) or not isinstance(preset.get("parameters"), dict):
        raise ValueError(f"Preset {name!r} requires a parameters mapping")
    params = preset["parameters"]
    for key in (*BODY_KEYS, *TYRE_KEYS):
        _check_number(key, params.get(key), signed=key == "E")
    if not is_14dof:
        return preset

    chassis = preset.get("chassis")
    limits = preset.get("actuators")
    if not isinstance(chassis, dict) or not isinstance(limits, dict):
        raise ValueError(f"Preset {name!r} requires chassis and actuators for the 14-DOF model")
    # Older run.yaml files contain a fallback radius and optional track/height overrides.
    if saved is not None:
        fallback_radius = chassis.pop("wheel_radius", None)
        if params.get("rF", 0) == 0 and fallback_radius is not None:
            params["rF"] = fallback_radius
        for key, source in (("front_track", "T"), ("rear_track", "T"),
                            ("roll_height", "h"), ("pitch_height", "h")):
            if key in chassis and chassis[key] is None:
                chassis[key] = params[source]
    _check_number("rF", params.get("rF"))
    _check_chassis(chassis, params["m"])
    for key in ACTUATOR_KEYS:
        _check_number(key, limits.get(key))
    return preset


def chassis_tensors(chassis, body):
    """Copy one row to the simulation device, then allocate independent environment rows."""
    values = []
    widths = {}
    for name, value in chassis.items():
        if value is None:
            continue
        if name in WHEEL_PAIRS:
            front, rear = value
            value = (front, front, rear, rear)
        if name in SCALAR_KEYS:
            value = (value,)
        values.extend(value)
        widths[name] = len(value)

    row = body.new_tensor(values)
    if not torch.isfinite(row).all():
        raise ValueError("Chassis parameters exceed the simulation dtype")
    # Keep each field contiguous across environments for the dynamics kernels.
    result = {}
    for name, field in zip(widths, row.split(list(widths.values()))):
        result[name] = field.expand(body.shape[0], -1).clone().squeeze(1)
    if chassis["lateral_tyre"] is None:
        result["lateral_tyre"] = None
    return result


def standalone_parameters(body):
    """Support direct 14-DOF calls that supply only body and tyre tensors."""
    preset = load_preset("xcar", None, True)
    chassis = chassis_tensors(preset["chassis"], body)
    # Read these from p_body during the forward pass so they remain differentiable.
    chassis["front_track"] = chassis["rear_track"] = None
    chassis["roll_height"] = chassis["pitch_height"] = None
    radius = torch.where(body[:, 7:8] == 0, preset["parameters"]["rF"], body[:, 7:8])
    return torch.cat((body[:, :7], radius), dim=1), chassis
