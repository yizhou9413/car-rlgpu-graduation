const wheels = ["fr", "fl", "rr", "rl"];

export const demoRun = {
  id: "demo",
  name: "交互演示",
  algorithm: "ppo",
  task: "fixed_circle_iwd",
  preset: "sport_sedan_ev",
  device: "浏览器",
  vehicle_model: "14dof",
  num_envs: 128,
  dt: 0.01,
  period: 0.25,
  features: { domain_randomization: "small", stochastic_force: false, adversarial: false },
  scene: {
    type: "fixed_circle",
    label: "固定圆漂移",
    center: [0, 2.9 / 0.35],
    radius: 2.9 / 0.35,
    vehicle_length: 2.9,
    vehicle_width: 1.62,
  },
  groups: {
    state: {
      label: "车身状态",
      columns: [
        "x_m",
        "y_m",
        "yaw_rad",
        "vx_world_m_s",
        "vy_world_m_s",
        "yaw_rate_rad_s",
        "heave_m",
        "roll_rad",
        "pitch_rad",
      ],
    },
    action: {
      label: "物理控制指令",
      columns: ["steer_rad", ...wheels.map(w => `torque_${w}_nm`), ...wheels.map(w => `active_suspension_${w}_n`)],
    },
    diagnostics: { label: "运动状态", columns: ["speed_m_s", "sideslip_rad", "heave_accel_m_s2"] },
    tyre: { label: "Pacejka 轮胎参数", columns: ["B", "C", "D", "E"] },
  },
  metrics: {
    mean_reward: { label: "平均单步奖励", color: "#4f58e9" },
    episode_return: { label: "平均回合回报", color: "#118b71" },
    completed: { label: "已结束回合", color: "#62718d" },
    timeout_rate: { label: "到达时限比例", color: "#a35622" },
  },
};

const tasks = { fixed_circle_iwd: "固定圆漂移", moose: "麋鹿测试 · 双移线", singlelane: "单移线稳定性" };
const tracking = [
  "reference_y_m",
  "reference_yaw_rad",
  "lateral_error_m",
  "heading_error_rad",
  "progress",
  "lltr_front",
  "lltr_rear",
  "util_fr",
  "util_fl",
  "util_rr",
  "util_rl",
  "success",
  "failed",
  "time_out",
];

function laneScene(task) {
  const single = task === "singlelane";
  const end = single ? 70 : 97;
  const shift = (x, a, b) => (1 - Math.cos(Math.PI * Math.min(1, Math.max(0, (x - a) / (b - a))))) / 2;
  const reference = Array.from({ length: end * 4 + 1 }, (_, i) => {
    const x = i / 4;
    return [x, single ? 3.5 * shift(x, 20, 40) : 3.2 * (shift(x, 22, 40) - shift(x, 51, 67))];
  });
  return {
    type: "lane_change",
    label: tasks[task],
    reference,
    lateral_limit: single ? 2 : 1.9,
    finish_x: single ? 67 : 92,
    vehicle_length: 2.9,
    vehicle_width: 1.62,
  };
}

export function demonstration() {
  const run = structuredClone(demoRun);
  run.planned_global_steps = 262144;
  let domain = 0.12,
    step = 768,
    ids = [],
    history = [];
  function metrics(s) {
    const noise = 0.042 * Math.sin(1.18 * s) + 0.036 * Math.cos(0.49 * s) + 0.03 * Math.sin(s / 7);
    const progress = 1 - Math.exp(-s / 370);
    const timeout = 0.74 + 0.1 * progress;
    return {
      step: s * run.num_envs,
      mean_reward: 0.56 + 0.94 * progress + 0.085 * Math.sin(s / 53) + noise,
      episode_return: 84 + 128 * progress + 7 * Math.sin(s / 52) + 80 * noise,
      completed: Math.floor(s / 4),
      timeout_rate: run.scene.type === "fixed_circle" ? timeout : 0.08,
      ...(run.scene.type === "lane_change" ? { success_rate: timeout - 0.1 } : {}),
    };
  }
  function resample() {
    const pool = Array.from({ length: run.num_envs }, (_, i) => i);
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    ids = pool.slice(0, 100).sort((a, b) => a - b);
  }
  function setTask(task) {
    run.task = task;
    run.groups = structuredClone(demoRun.groups);
    run.metrics = structuredClone(demoRun.metrics);
    const circle = task === "fixed_circle_iwd";
    run.scene = circle ? demoRun.scene : laneScene(task);
    if (!circle) {
      run.groups.tracking = { label: "轨迹跟踪与稳定性", columns: tracking };
      run.metrics.success_rate = { label: "累计成功率" };
    }
    const columns = circle
      ? [
          "tracking_progress",
          "tracking_radius",
          "tracking_direction",
          "tracking_low_speed",
          "drift_sideslip",
          "drift_yaw_rate",
          "drift_front_slip",
        ]
      : [
          "tracking_progress",
          "tracking_lateral",
          "tracking_heading",
          "tracking_speed",
          "stability_sideslip",
          "stability_load_transfer",
          "stability_tyre_utilization",
          "settling_yaw_rate",
          "settling_steer",
        ];
    columns.push(
      "ride_roll",
      "ride_pitch",
      "ride_heave_accel",
      "control_steer_change",
      "control_torque_change",
      "control_suspension_change",
      "control_torque_effort",
      "control_suspension_effort",
    );
    if (!circle) columns.push("terminal_success");
    columns.push("terminal_failure");
    run.groups.rewards = { label: "演示奖励分项", columns: columns.map(n => "reward_" + n) };
    history = [];
    step = 768;
    for (let s = 60; s < step; s += 6) history.push(metrics(s));
    resample();
  }

  function position(s, id) {
    if (run.scene.type === "fixed_circle") {
      const a = s * (0.008 + (id % 9) * 0.00055) + id * 2.31;
      const r = run.scene.radius * (1 + Math.sin(a * 2 + id) * domain);
      return [r * Math.cos(a), run.scene.center[1] + r * Math.sin(a), a + Math.PI / 2 + 0.82 + 0.12 * Math.sin(a)];
    }
    const x = (run.scene.finish_x * s) / 360;
    const i = Math.round(x * 4);
    const ref = run.scene.reference;
    const heading = Math.atan((ref[i + 1][1] - ref[i][1]) * 4);
    const lateral = domain * 3 * Math.sin(x / 9 + id);
    return [x, ref[i][1] + lateral, heading + 0.04 * Math.cos(x / 9 + id), ref[i][1], heading];
  }

  // Synthetic signals illustrate the UI only. No training actions are sent.
  function frame() {
    step += 6;
    const current = metrics(step);
    history.push(current);
    if (history.length > 300) history.shift();
    const circle = run.scene.type === "fixed_circle";
    const envs = ids.map(id => {
      const offset = step + id * 11 + 120;
      const episodeStep = ((offset - 1) % 360) + 1;
      const s = circle ? step : episodeStep;
      const [x, y, yaw, refY, heading] = position(s, id);
      const speed = (circle ? 3.8 : 20) + 0.85 * Math.sin(yaw + id);
      const slip = circle ? -0.82 - 0.12 * Math.sin(yaw) : 0.035 * Math.cos(id + x / 7);
      const rate = circle ? speed / run.scene.radius : 1.5 * yaw;
      const roll = 0.05 * Math.cos(yaw),
        pitch = 0.024 * Math.sin(yaw);
      const outcome = episodeStep === 360 ? (id % 5 ? (circle ? 2 : 3) : 1) : 0;
      const rewards = circle
        ? [0.6, -(domain ** 2), -0.04, 0, 1.37 - 2 * (slip + 1) ** 2, -0.015, -0.023]
        : [
            1.5,
            -1.5 * (y - refY) ** 2,
            -0.5 * (yaw - heading) ** 2,
            -0.02 * (speed - 20) ** 2,
            -0.08,
            0,
            -0.02,
            -0.01,
            -0.02,
          ];
      rewards.push(-8 * roll ** 2, -8 * pitch ** 2, -0.001, -0.004, -0.003, -0.002, -0.003, -0.006);
      if (!circle) rewards.push(outcome === 3 ? 30 : 0);
      if (outcome === 1) rewards.fill(0);
      rewards.push(outcome === 1 ? -50 : 0);
      const reward = rewards.reduce((a, b) => a + b, 0);
      const trail = Array.from({ length: Math.min(Math.ceil(episodeStep / 6), 32) }, (_, i) =>
        position(s - 6 * i, id).slice(0, 2),
      ).reverse();
      const row = {
        id,
        episode: Math.ceil(offset / 360),
        episode_step: episodeStep,
        outcome,
        rewards,
        reward,
        return: episodeStep * (1.06 + 0.11 * Math.sin(id)),
        trail,
        state: [
          x,
          y,
          yaw,
          speed * Math.cos(yaw + slip),
          speed * Math.sin(yaw + slip),
          rate,
          0.003 * Math.sin(yaw),
          roll,
          pitch,
        ],
        action: [circle ? 0.18 * Math.cos(id / 2 + yaw) : yaw * 0.45, 120, 130, 240, 210, 420, 390, -260, -300],
        diagnostics: [speed, slip, 0.22 * Math.sin(yaw)],
        tyre: [
          10.8 * (1 + domain * Math.cos(id)),
          1.65 * (1 + domain * Math.sin(id)),
          0.92 + domain * Math.cos(id * 2),
          0.35,
        ],
      };
      if (!circle)
        row.tracking = [
          refY,
          heading,
          y - refY,
          yaw - heading,
          x / run.scene.reference.at(-1)[0],
          roll * 6,
          roll * 7,
          0.73,
          0.68,
          0.78,
          0.67,
          +(outcome === 3),
          +(outcome === 1),
          +(outcome === 2),
        ];
      return row;
    });
    return {
      version: 1,
      status: "running",
      captured_at: Date.now() / 1000,
      step,
      global_step: current.step,
      metrics: current,
      history: history.slice(),
      envs,
    };
  }
  setTask(run.task);
  return {
    run,
    frame,
    resample,
    tasks,
    setTask,
    setAlgorithm(value) {
      run.algorithm = value || "ppo";
    },
    domainPercent() {
      return Math.round(domain * 100);
    },
    setDomain(value) {
      domain = value;
      run.features.domain_randomization = value ? Math.round(value * 100) + "% · 演示" : null;
    },
  };
}
