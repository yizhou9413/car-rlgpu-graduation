import math
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent / "configs"


@dataclass(frozen=True)
class Algorithm:
    module: str
    replay: bool = False
    lr_schedules: tuple = ("adaptive", "linear", "constant")


ALGORITHMS = {
    "ppo": Algorithm("cleanrl.vehicle_ppo"),
    "rarl": Algorithm("cleanrl.vehicle_rarl", lr_schedules=("constant",)),
    "sac": Algorithm("cleanrl.vehicle_offpolicy", replay=True, lr_schedules=("constant",)),
    "td3": Algorithm("cleanrl.vehicle_offpolicy", replay=True, lr_schedules=("constant",)),
}


def read_yaml(path):
    import yaml

    with path.open(encoding="utf-8") as stream:
        try:
            data = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def merge_config(default, override, field):
    if isinstance(default, dict):
        if not isinstance(override, dict):
            raise ValueError(f"{field} must be a mapping")
        for key, value in override.items():
            key_path = f"{field}.{key}"
            if key not in default:
                raise ValueError(f"Unknown configuration key {key_path}")
            default[key] = merge_config(default[key], value, key_path)
        return default
    if isinstance(default, float) and type(override) in (int, float):
        if not math.isfinite(override):
            raise ValueError(f"{field} must be finite")
        return float(override)
    if type(override) is not type(default):
        raise ValueError(f"{field} must be of type {type(default).__name__}")
    return override


def restore_algorithm_config(default, saved, field, dt):
    """Convert old RARL group coefficients using the original control period."""
    adv = saved.get("adversary")
    if isinstance(adv, dict) and "alpha" in adv:
        adv = adv.copy()
        coefficients = adv.pop("alpha")
        adv["tau"] = {}
        for group, channels in default["adversary"]["tau"].items():
            alpha = coefficients.get(group, 0)
            if not 0 < alpha <= 1:
                raise ValueError(f"Invalid saved adversary.alpha.{group}")
            adv["tau"][group] = dict.fromkeys(channels, dt * (1 / alpha - 1))
        adv["abc_scale"] = dict.fromkeys(adv["tau"], 1.0)
        adv["hold_height_mass"] = False
        saved = {**saved, "adversary": adv}
    return merge_config(default, saved, field)


def load_config(name, override_path=None):
    config = read_yaml(CONFIG_DIR / f"{name}.yaml")
    if override_path is not None:
        config = merge_config(config, read_yaml(override_path), str(override_path))
    return config
