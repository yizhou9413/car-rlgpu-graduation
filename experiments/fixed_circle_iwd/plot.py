import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt


WHEELS = ("FR", "FL", "RR", "RL")


def plot_signal(ax, time, values, label, series=()):
    lines = ax.plot(time, values)
    ax.set_ylabel(label)
    ax.grid(alpha=0.25)
    if series:
        ax.legend(lines, series, ncol=len(series), fontsize="small")


def plot_14dof(data, output):
    time = data["time_s"].numpy()
    state, action, diagnostics = (data[name].numpy() for name in ("state", "action", "diagnostics"))
    state_cols, diag_cols = (data["columns"][name] for name in ("state", "diagnostics"))
    state_index = {name: index for index, name in enumerate(state_cols)}
    diag_index = {name: index for index, name in enumerate(diag_cols)}
    fig, axes = plt.subplots(4, 2, figsize=(10, 9), sharex=True, constrained_layout=True)
    signals = (
        (diagnostics[:, diag_index["speed_m_s"]], "Speed [m/s]", ()),
        (diagnostics[:, diag_index["sideslip_rad"]], "Sideslip [rad]", ()),
        (action[:, 0], "Steering [rad]", ()),
        (state[:, state_index["yaw_rate_rad_s"]], "Yaw rate [rad/s]", ()),
        (action[:, 1:5], "Wheel torque [N·m]", WHEELS),
        (state[:, [state_index[f"omega_{wheel.lower()}_rad_s"] for wheel in WHEELS]], "Wheel speed [rad/s]", WHEELS),
        (diagnostics[:, [diag_index[f"longitudinal_slip_{wheel.lower()}"] for wheel in WHEELS]],
         "Longitudinal slip", WHEELS),
        (diagnostics[:, [diag_index["ax_world_m_s2"], diag_index["ay_world_m_s2"]]],
         "Acceleration [m/s²]", ("World X", "World Y")),
    )
    for ax, (values, label, series) in zip(axes.flat, signals):
        plot_signal(ax, time, values, label, series)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.savefig(f"{output}_state.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(10, 7.5), sharex=True, constrained_layout=True)
    signals = (
        (state[:, state_index["heave_m"]], "Body heave [m]", ()),
        (state[:, [state_index["roll_rad"], state_index["pitch_rad"]]], "Body angle [rad]", ("Roll", "Pitch")),
        (diagnostics[:, diag_index["heave_accel_m_s2"]], "Heave acceleration [m/s²]", ()),
        (diagnostics[:, [diag_index[f"fz_{wheel.lower()}_n"] for wheel in WHEELS]], "Tyre load [N]", WHEELS),
        (action[:, 5:9], "Active suspension command [N]", WHEELS),
        (diagnostics[:, [diag_index[f"suspension_force_{wheel.lower()}_n"] for wheel in WHEELS]],
         "Total suspension force [N]", WHEELS),
    )
    for ax, (values, label, series) in zip(axes.flat, signals):
        plot_signal(ax, time, values, label, series)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.savefig(f"{output}_suspension.png", dpi=180)
    plt.close(fig)
    return state[:, :3], data["metadata"].get("reference_radius_m", 1.0)


def plot_planar(data, output):
    state, action, diagnostics, _ = (torch.stack(series).numpy() for series in zip(*data))
    steps = np.arange(len(data))
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.5), sharex=True, constrained_layout=True)
    signals = (
        (diagnostics[:, 7], "Sideslip [rad]", ()),
        (diagnostics[:, 6], "Speed [m/s]", ()),
        (action[:, 0], "Steering [rad]", ()),
        (action[:, 1:3], "Wheel speed command [m/s]", ("Front", "Rear")),
        (diagnostics[:, 16:20], "Longitudinal slip", WHEELS),
        (diagnostics[:, 20:24], "Lateral slip", WHEELS),
    )
    for ax, (values, label, series) in zip(axes.flat, signals):
        plot_signal(ax, steps, values, label, series)
    for ax in axes[-1]:
        ax.set_xlabel("Step")
    fig.savefig(f"{output}_state.png", dpi=180)
    plt.close(fig)
    return state[:, :3], 1.0


def plot_trajectory(pose, radius, output, reference=None):
    fig, ax = plt.subplots(constrained_layout=True)
    if reference is None:
        theta = np.linspace(0, 2 * np.pi, 200)
        reference = np.stack((radius * np.cos(theta), radius * (1 + np.sin(theta))), axis=1)
        ax.set_aspect("equal", "box")
    else:
        reference = np.asarray(reference)
        fig.set_size_inches(11, 4)
        ax.grid(alpha=.25)
    ax.plot(pose[:, 0], pose[:, 1], label="Vehicle")
    ax.plot(reference[:, 0], reference[:, 1], "r--", label="Reference")
    positions = pose[::max(1, len(pose) // 20)]
    ax.quiver(positions[:, 0], positions[:, 1], np.cos(positions[:, 2]), np.sin(positions[:, 2]),
              angles="xy", scale_units="xy", scale=1 / (0.15 * radius))
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.legend()
    fig.savefig(f"{output}_trajectory.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-file", type=Path)
    source.add_argument("--run-dir", type=Path, help="Training or evaluation directory")
    parser.add_argument("--filename", type=Path)
    args = parser.parse_args()
    data_file = args.data_file
    if data_file is None:
        if args.run_dir is None:
            runs = Path(__file__).resolve().parents[2] / "runs"
            candidates = (*runs.glob("*/evaluations/*/*.pth"), *runs.glob("*/*.pth"))
        else:
            candidates = (*args.run_dir.glob("*.pth"), *args.run_dir.glob("evaluations/*/*.pth"))
        data_file = max(candidates, key=lambda path: path.stat().st_mtime_ns, default=None)
        if data_file is None:
            parser.error("No saved rollout found. Select it with --run-dir or --data-file.")
    output = data_file.with_suffix("")
    if args.filename is not None:
        output = data_file.parent / args.filename
    data = torch.load(data_file, map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        if data.get("format_version") != 1:
            parser.error("Unsupported rollout format version.")
        pose, radius = plot_14dof(data, output)
    else:
        pose, radius = plot_planar(data, output)
    reference = data["metadata"].get("reference_xy_m") if isinstance(data, dict) else None
    if isinstance(data, dict) and "tracking" in data:
        columns = data["columns"]["tracking"]
        if "reference_x_m" in columns:
            indices = [columns.index(name) for name in ("reference_x_m", "reference_y_m")]
            reference = data["tracking"][:, indices].numpy()
    plot_trajectory(pose, radius, output, reference)


if __name__ == "__main__":
    main()
