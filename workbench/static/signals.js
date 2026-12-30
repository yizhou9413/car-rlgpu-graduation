const signalLabels = {
  reference_x_m: "参考 X · m",
  curvature_m_inv: "参考曲率 · 1/m",
  target_speed_m_s: "目标车速 · m/s",
  speed_error_m_s: "车速误差 · m/s",
  drive_work_j: "轮端绝对功 · J",
  suspension_work_j: "悬架绝对功 · J",
  external_plan: "外部参考",
  plan_updates: "轨迹更新次数",
  remaining_s: "剩余参考时间 · s",
  plan_age_s: "计划已用时间 · s",
  control_time_s: "回合控制时间 · s",
  plan_delay_s: "规划延迟 · s",
  planner_due: "规划更新时刻",
  remaining_m: "剩余参考长度 · m",
  reference_y_m: "参考 Y · m",
  reference_yaw_rad: "参考航向 · rad",
  lateral_error_m: "横向误差 · m",
  heading_error_rad: "航向误差 · rad",
  progress: "道路进度",
  lltr_front: "前轴载荷转移率",
  lltr_rear: "后轴载荷转移率",
  util_fr: "右前轮摩擦利用率",
  util_fl: "左前轮摩擦利用率",
  util_rr: "右后轮摩擦利用率",
  util_rl: "左后轮摩擦利用率",
  success: "成功",
  failed: "失败",
  time_out: "超时",
  x_m: "全局 X · m",
  y_m: "全局 Y · m",
  yaw_rad: "航向角 · rad",
  vx_world_m_s: "全局纵向速度 · m/s",
  vy_world_m_s: "全局横向速度 · m/s",
  yaw_rate_rad_s: "横摆角速度 · rad/s",
  heave_m: "车身垂向位移 · m",
  roll_rad: "侧倾角 · rad",
  pitch_rad: "俯仰角 · rad",
  roll_rate_rad_s: "侧倾角速度 · rad/s",
  pitch_rate_rad_s: "俯仰角速度 · rad/s",
  heave_rate_m_s: "垂向速度 · m/s",
  steer_rad: "前轴转角 · rad",
  speed_m_s: "车速 · m/s",
  sideslip_rad: "质心侧偏角 · rad",
  ax_world_m_s2: "全局纵向加速度 · m/s²",
  ay_world_m_s2: "全局横向加速度 · m/s²",
  yaw_accel_rad_s2: "横摆角加速度 · rad/s²",
  heave_accel_m_s2: "垂向加速度 · m/s²",
  roll_accel_rad_s2: "侧倾角加速度 · rad/s²",
  pitch_accel_rad_s2: "俯仰角加速度 · rad/s²",
  x_rate_m_s: "X 方向速度 · m/s",
  y_rate_m_s: "Y 方向速度 · m/s",
  psi_rate_rad_s: "航向角速度 · rad/s",
  dz_dt_m_s: "垂向速度 · m/s",
  droll_dt_rad_s: "侧倾角速度 · rad/s",
  dpitch_dt_rad_s: "俯仰角速度 · rad/s",
  fy_ext_n: "外部侧向力 · N",
  mz_ext_nm: "横摆力矩 · N·m",
  mx_ext_nm: "侧倾力矩 · N·m",
  my_ext_nm: "俯仰力矩 · N·m",
  k: "扰动强度 k",
  delta_mu_l: "左侧附着变化",
  delta_mu_r: "右侧附着变化",
  delta_bx_ratio: "纵向刚度变化率",
  delta_by_ratio: "横向刚度变化率",
  delta_height_m: "质心高度变化 · m",
  delta_sprung_mass_kg: "簧载质量变化 · kg",
  B: "B · 刚度因子",
  C: "C · 形状因子",
  D: "D · 名义附着系数",
  E: "E · 曲率因子",
};
const wheelLabels = {
  torque: "扭矩 · N·m",
  active_suspension: "主动悬架力 · N",
  suspension_force: "悬架合力 · N",
  unsprung_height: "簧下位移 · m",
  unsprung_speed: "簧下速度 · m/s",
  unsprung_accel: "簧下加速度 · m/s²",
  omega: "角速度 · rad/s",
  omega_accel: "角加速度 · rad/s²",
  dzu_dt: "垂向速度 · m/s",
  vx_local: "纵向速度 · m/s",
  vy_local: "横向速度 · m/s",
  longitudinal_slip: "纵向滑移率",
  lateral_slip: "横向滑移率",
  combined_slip: "综合滑移率",
  friction_coefficient: "附着系数",
  slip_direction: "滑移方向 · rad",
  friction_x: "纵向附着",
  friction_y: "横向附着",
  fx_body: "纵向力 · N",
  fy_body: "横向力 · N",
  fz: "垂向载荷 · N",
  noise_fx: "纵向扰动 · N",
  noise_fy: "横向扰动 · N",
};
const wheelNames = { fr: "右前", fl: "左前", rr: "右后", rl: "左后" };

function labelOf(name) {
  if (signalLabels[name]) return signalLabels[name];
  const preview = name.match(/^preview_(\d+)_(.+)$/);
  if (preview) {
    const labels = { x_m: "前向 · m", y_m: "左向 · m", sin_yaw: "航向 sin", cos_yaw: "航向 cos", valid: "有效" };
    return `点 ${preview[1]} · ${labels[preview[2]] || signalLabels[preview[2]] || preview[2]}`;
  }
  if (name.startsWith("obs_")) return "观测量 " + name.slice(4);
  if (name.startsWith("pro_")) return labelOf(name.slice(4));
  if (name.startsWith("raw_")) return labelOf(name.slice(4)).split(" · ")[0] + " · 归一化";
  if (name.startsWith("delta_")) return "Δ " + labelOf(name.slice(6));
  const match = name.match(/^(.+)_(fr|fl|rr|rl)(?:_|$)/);
  return match && wheelLabels[match[1]] ? wheelNames[match[2]] + "轮" + wheelLabels[match[1]] : name;
}
const shortGroups = {
  tracking: "跟踪",
  route: "路径",
  preview: "预瞄",
  protagonist: "主角",
  adversary: "对抗",
  adversary_raw: "对手",
  state: "状态",
  action: "控制",
  tyre: "轮胎",
  disturbance: "扰动",
  diagnostics: "诊断",
  observation: "观测",
};
const rewardGroups = {
  tracking: "轨迹跟踪",
  stability: "行驶稳定",
  settling: "移线回正",
  drift: "漂移控制",
  ride: "车身姿态",
  control: "执行器",
  energy: "机械功耗",
  terminal: "终止奖励",
};
const terms = {
  drive: "轮端做功",
  suspension: "悬架做功",
  progress: "前进量",
  lateral: "横向误差",
  heading: "航向误差",
  speed: "速度误差",
  radius: "半径误差",
  direction: "切向误差",
  low_speed: "低速",
  sideslip: "质心侧偏",
  yaw_rate: "横摆角速度",
  front_slip: "前轮纵滑",
  load_transfer: "载荷转移",
  tyre_utilization: "轮胎利用率",
  steer: "前轴回正",
  roll: "侧倾",
  pitch: "俯仰",
  heave_accel: "垂向加速度",
  steer_change: "转向变化",
  torque_change: "扭矩变化",
  suspension_change: "悬架力变化",
  torque_effort: "轮端扭矩",
  suspension_effort: "悬架力",
  success: "成功",
  failure: "失败",
};
const quick = [
  ["diagnostics", "speed_m_s", "车速", "m/s", 30],
  ["diagnostics", "sideslip_rad", "质心侧偏角", "rad", 1.5],
  ["state", "yaw_rate_rad_s", "横摆角速度", "rad/s", 2],
  ["action", "steer_rad", "前轴转角", "rad", 0.5],
  ["state", "roll_rad", "侧倾角", "rad", 0.15],
  ["state", "pitch_rad", "俯仰角", "rad", 0.15],
];

function parseReward(name) {
  const [, group, ...rest] = name.split("_");
  return [group, terms[rest.join("_")] || rest.join("_")];
}

function signalMetrics(run, signal) {
  const result = {};
  for (const [group, key, label, unit] of quick) {
    result["env_" + key] = { label: label + " · " + unit, read: row => signal(row, group, key) };
  }
  if (run.groups.tracking) {
    for (const key of ["lateral_error_m", "heading_error_rad", "target_speed_m_s", "speed_error_m_s", "curvature_m_inv", "lltr_front", "lltr_rear"]) {
      if (!run.groups.tracking.columns.includes(key)) continue;
      result["env_" + key] = { label: labelOf(key), read: row => signal(row, "tracking", key) };
    }
  }
  result.env_reward = { label: "单步奖励", read: row => row.reward };
  const columns = run.groups.rewards?.columns || [];
  for (const name of new Set(columns.map(col => parseReward(col)[0]))) {
    const indices = columns.flatMap((col, i) => (parseReward(col)[0] === name ? [i] : []));
    result["env_reward_" + name] = {
      label: (rewardGroups[name] || name) + "奖励",
      read: row => indices.reduce((sum, i) => sum + row.rewards[i], 0),
    };
  }
  return result;
}

export { labelOf, shortGroups, rewardGroups, quick, parseReward, signalMetrics };
