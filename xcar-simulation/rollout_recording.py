import csv
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


WHEELS = ("fr", "fl", "rr", "rl")


def _per_wheel(name, unit=None):
    return tuple(f"{name}_{wheel}_{unit}" if unit else f"{name}_{wheel}" for wheel in WHEELS)


STATE_COLUMNS = (
    "x_m", "y_m", "yaw_rad", "vx_world_m_s", "vy_world_m_s", "yaw_rate_rad_s",
    "heave_m", "roll_rad", "pitch_rad", "heave_rate_m_s", "roll_rate_rad_s", "pitch_rate_rad_s",
) + (
    _per_wheel("unsprung_height", "m") + _per_wheel("unsprung_speed", "m_s") + _per_wheel("omega", "rad_s")
)

ACTION_COLUMNS = (
    ("steer_rad",) + _per_wheel("torque", "nm") + _per_wheel("active_suspension", "n")
)

DIAGNOSTIC_COLUMNS = (
    "x_rate_m_s", "y_rate_m_s", "psi_rate_rad_s", "ax_world_m_s2", "ay_world_m_s2",
    "yaw_accel_rad_s2", "speed_m_s", "sideslip_rad",
) + (
    _per_wheel("vx_local", "m_s") + _per_wheel("vy_local", "m_s")
    + _per_wheel("longitudinal_slip") + _per_wheel("lateral_slip") + _per_wheel("combined_slip")
    + _per_wheel("friction_coefficient") + _per_wheel("slip_direction", "rad")
    + _per_wheel("friction_x") + _per_wheel("friction_y")
    + _per_wheel("fz", "n") + _per_wheel("fx_body", "n") + _per_wheel("fy_body", "n")
) + (
    "dz_dt_m_s", "droll_dt_rad_s", "dpitch_dt_rad_s", "heave_accel_m_s2", "roll_accel_rad_s2", "pitch_accel_rad_s2",
) + (
    _per_wheel("dzu_dt", "m_s") + _per_wheel("unsprung_accel", "m_s2") + _per_wheel("omega_accel", "rad_s2")
    + _per_wheel("suspension_force", "n")
)


class RolloutRecorder:
    """Record the first vehicle in a 14-DOF evaluation batch."""

    def __init__(self, preset_name, dt):
        self.metadata = {"preset": preset_name, "dt_s": float(dt), "vehicle_model": "14dof"}
        self.clear()

    def clear(self):
        self.steps = []
        self.frames = []
        self.extra_columns = {}

    def append(self, state, action, diagnostics, observation, *, step, extra=None):
        expected_sizes = (len(STATE_COLUMNS), len(ACTION_COLUMNS), len(DIAGNOSTIC_COLUMNS))
        actual_sizes = tuple(tensor.numel() for tensor in (state, action, diagnostics))
        if actual_sizes != expected_sizes:
            raise ValueError(f"Expected rollout widths {expected_sizes}, got {actual_sizes}")
        extra = extra or {}
        columns = {name: labels for name, (labels, _) in extra.items()}
        if self.frames and self.extra_columns != columns:
            raise ValueError("Rollout signals must be consistent across steps")
        self.extra_columns = columns
        signals = (state, action, diagnostics, observation, *(values[0] for _, values in extra.values()))
        frame = tuple(tensor.detach().to(device="cpu", copy=True) for tensor in signals)
        self.frames.append(frame)
        self.steps.append(step)

    def save(self, output_dir="data"):
        """Write the same named signals to a PTH file and a flat CSV."""
        if not self.frames:
            raise ValueError("Cannot save an empty rollout. Record at least one step first.")

        states, actions, diagnostics, observations, *extra = (torch.stack(series) for series in zip(*self.frames))
        steps = torch.tensor(self.steps, dtype=torch.int64)
        time_s = steps.to(torch.float64) * self.metadata["dt_s"]
        columns = {
            "state": STATE_COLUMNS,
            "action": ACTION_COLUMNS,
            "diagnostics": DIAGNOSTIC_COLUMNS,
            "observation": tuple(f"obs_{index}" for index in range(observations.shape[1])),
            **self.extra_columns,
        }
        data = {
            "format_version": 1,
            "metadata": dict(self.metadata),
            "columns": columns,
            "step": steps,
            "time_s": time_s,
            "state": states,
            "action": actions,
            "diagnostics": diagnostics,
            "observation": observations,
            **dict(zip(self.extra_columns, extra)),
        }

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stem = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        pth_path, csv_path = directory / f"{stem}.pth", directory / f"{stem}.csv"
        with TemporaryDirectory(dir=directory) as scratch:
            temp_pth, temp_csv = Path(scratch) / pth_path.name, Path(scratch) / csv_path.name
            torch.save(data, temp_pth)
            with temp_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("step", "time_s", *(name for labels in columns.values() for name in labels)))
                values = torch.cat([data[group] for group in columns], dim=1).tolist()
                writer.writerows((step, t, *row) for step, t, row in zip(self.steps, time_s.tolist(), values))
            temp_pth.replace(pth_path)
            temp_csv.replace(csv_path)
        return pth_path, csv_path
