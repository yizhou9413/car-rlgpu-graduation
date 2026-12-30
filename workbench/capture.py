"""Environment-specific telemetry schemas. Tensors stay on the training device."""


def vehicle_capture(env, scene):
    from rollout_recording import ACTION_COLUMNS, DIAGNOSTIC_COLUMNS, STATE_COLUMNS, WHEELS

    def signals():
        groups = {
            "state": env.s,
            "action": env.u,
            "diagnostics": env.es,
            "tyre": env.p_tyre,
            "observation": env.current_obs,
        }
        if "tracking" in headings:
            groups["tracking"] = env.tracking_signals()
        if "route" in headings:
            groups["preview"] = env.preview.flatten(1)
            groups["route"] = env.plans.path[:, :, :2].flatten(1)
        if env.disturbance is not None:
            groups["disturbance"] = env.disturbance
        if env.adversary is not None:
            groups.update({key: values for key, (_, values) in env.adversary.signals().items()})
        return groups

    headings = {
        "state": ("车身与车轮状态", STATE_COLUMNS),
        "action": ("物理控制指令", ACTION_COLUMNS),
        "diagnostics": ("轮胎与悬架诊断", DIAGNOSTIC_COLUMNS),
        "tyre": ("Pacejka 轮胎参数", ("B", "C", "D", "E")),
        "observation": ("策略观测", tuple(f"obs_{i}" for i in range(env.num_states))),
    }
    if scene["type"] == "trajectory_tracking":
        columns = tuple(f"{axis}_{i}_m" for i in range(env.plans.size) for axis in ("x", "y"))
        headings["preview"] = ("自车系轨迹预瞄", env.preview_columns)
        headings["route"] = ("当前参考路径", columns)
    if hasattr(env, "tracking_columns"):
        headings["tracking"] = ("轨迹跟踪与稳定性", env.tracking_columns)
    if env.disturbance is not None:
        columns = tuple(f"noise_{axis}_{wheel}_n" for axis in ("fx", "fy") for wheel in WHEELS)
        headings["disturbance"] = ("随机扰动力", columns)

    if env.adversary is not None:
        labels = {"protagonist": "主角原指令", "adversary_raw": "对手归一化动作", "adversary": "对抗强度与物理扰动"}
        for name, (columns, _) in env.adversary.signals().items():
            headings[name] = (labels[name], columns)

    scene.update({
        "vehicle_length": env.p_body[0, :2].sum().item(),
        "vehicle_width": env.p_body[0, 6].item(),
    })
    return scene, {key: {"label": label, "columns": cols} for key, (label, cols) in headings.items()}, signals


def fixed_circle(env):
    return vehicle_capture(env, {
        "type": "fixed_circle", "label": "固定圆漂移", "center": [0, env.radius], "radius": env.radius,
    })


def lane_change(env):
    points = env.rollout_recorder.metadata["reference_xy_m"]
    stride = max(1, len(points) // 120)
    return vehicle_capture(env, {
        "type": "lane_change", "label": env.scene_label,
        "reference": points[:-1:stride] + [points[-1]],
        "lateral_limit": env.lateral_limit,
        "finish_x": env.road_end_x - env.finish_margin,
    })


def trajectory_tracking(env):
    return vehicle_capture(env, {
        "type": "trajectory_tracking", "label": env.scene_label, "preview_times_s": env.preview_times, "lateral_limit": env.lateral_limit,
    })


CAPTURES = {
    "trajectory_tracking": trajectory_tracking,
    "fixed_circle_iwd": fixed_circle,
    "moose": lane_change,
    "singlelane": lane_change,
}
