# 仓库协作约定

## 架构要点

- `xcar-simulation/IWDCarDynamics.py` 实现 14 自由度车辆动力学。输入为前轴转角（rad）、四轮扭矩（N·m）和四路主动悬架力（N），轮序为右前、左前、右后、左后。仿真状态为 24 维。`presets.yaml` 集中维护每个车型的车身、轮胎、底盘参数与物理执行器限幅。
- `xcar-simulation/vehicle_parameters.py` 校验车型配置，并在环境初始化时将底盘参数转换为仿真设备上的批量张量。`env.chassis` 按字段访问，每个并行环境有独立的一行。添加底盘参数时要同步更新校验规则和 6 个 14 自由度车型。实验用 `env.preset_data` 保存可序列化的配置，复跑优先使用 `run.yaml` 中的车型快照。
- `xcar-simulation/gpu_vectorized_car_env.py` 负责批量仿真、动作限幅和积分。固定圆使用 `envs/fixed_circle_iwd.py` 的 34 维策略观测。双移线 `envs/moose.py` 和单移线 `envs/singlelane.py` 分别维护轨迹参数和奖励权重，共用 `envs/lane_change.py` 的 32 维缩放观测、跟踪与稳定性奖励、转向滤波和按行复位。移线任务通过 `info["success"]`、`info["time_outs"]` 区分成功与超时。训练器先读取终止步观测和超时标志，再复位完成行。
- 默认训练任务 `trajectory_tracking` 使用 `envs/trajectory_tracking.py` 的默认 130 维局部观测（38 维当前反馈、未来 4 秒 8 点预瞄和 2 组历史）和 9 路底盘控制。`envs/reference_trajectory.py` 管理逐行随机滚动路径与 `update_reference` 接口，`envs/planning_clock.py` 按每行控制步生成可延迟返回的规划请求。规划周期、轨迹采样、控制周期和 RK4 积分步长可独立配置，使用方法见 `envs/README.md`。与移线共用 `envs/integrated_control.py` 的转向滤波和轮胎诊断。跟踪任务统一使用 `cleanrl/cleanrl/vehicle_network.py` 的三分支融合网络，按环境提供的 `observation_groups` 拆分输入。
- `envs/rewards.py` 共用车身、控制代价和分项汇总。四个任务在训练和评估时都返回 `info["reward_<类别>_<子项>"]`，各项已加权，逐行相加得到单步奖励。评估 CSV 和 PTH 的 `rewards` 信号组保存相同分项。用 `python -m unittest discover -s tests -v` 检查奖励方向、终止和局部复位。
- `training/runners/` 包含 `run_ppo.py`、`run_sac.py`、`run_td3.py` 和 `run_rarl.py`，任务在 `training/environments.py` 的 `ENV_CLASSES` 注册，支持 `trajectory_tracking`、`fixed_circle_iwd`、`moose`、`singlelane`。对应的 YAML 集中在 `training/configs/`，可用 `--config` 加载实验覆盖文件。新增算法时，在 `training/config.py` 注册实现模块，并添加同名配置和启动脚本。
- `cleanrl/` 源自 CleanRL 上游提交 `fe8d8a0`。车辆算法在 `cleanrl/cleanrl/vehicle_*.py`，独立连续动作示例位于同一目录。策略动作以 `[-1, 1]` 表示，传入环境前乘一次车型的 `action_scale`。SAC 和 TD3 使用设备内回放，超时步以复位前观测计算目标值。
- `cleanrl/cleanrl/vehicle_rarl.py` 将 safe-control-gym 的双 PPO 交替更新接入批量车辆环境。`xcar-simulation/adversary.py` 管理 A 外力与力矩、B 物理参数、C 执行器共 19 路扰动。每回合按环境采样强度，滤波每控制步更新一次，局部复位清理指定行。在 `training/configs/rarl.yaml` 的 `algorithm.adversary` 下设置 `limits`、逐通道时间常数 `tau`（秒）和三组联开折减系数 `abc_scale`。开启 `hold_height_mass` 后，复位后首步确定高度和簧载质量偏移，PPO 仅在该步计入这两维。实际幅值上限和滤波系数保存在 `run.yaml` 的 `vehicle.adversary`。
- `xcar-simulation/rollout_recording.py` 负责评估的 CSV 和 PTH 格式。`experiments/fixed_circle_iwd/plot.py` 从评估文件读取圆半径或移线参考路径，绘制轨迹、运动状态和悬架响应。移线任务在 `tracking` 信号组保存跟踪误差、载荷转移、轮胎利用率和终止标志。
- `training/experiments.py` 集中管理仓库根目录的 `runs/`。训练目录名包含任务、算法、并行数、种子及 UTC 时间，默认车型为 `sport_sedan_ev`。训练和评估各保存可用 `--reproduce` 复跑的 `run.yaml`。
- `workbench/` 提供可经 SSH 转发的仿真页面。训练可选 `--workbench`，通过共用代理在复位前采集最多 100 个环境，每个运行保存独立的版本化快照。新增任务在 `capture.py` 登记信号和场景，可在 `static/scenes.js` 添加场景渲染。

## 会话维护

- 同主题迭代、修 Bug 或依赖上文时，使用 `codex exec resume <session_id> "当前任务"`。独立新任务或现有上下文跑偏时，从仓库根目录用 `codex exec --json` 开新会话。
- 从 `thread.started` 事件的 `thread_id` 或本地 Codex 会话元数据记录真实 `session_id`。工具内任务名本身无法用于 CLI 恢复；没有可验证的 ID 时填 `—`。
- 派发、移交或完成时更新下表的状态、关键输出及待办。继续相同主题时更新原条目。表中保留最近一次能接续工作的会话和必要的完成记录。
- 查看发布用的算法目录变更使用 `git status --short -- cleanrl/`。本地若保留了 CleanRL 的独立 checkout，也可以用 `git -C cleanrl status --short` 查看相对上游的差异。

## Agent 台账

| Agent | `session_id` | 主题 | 状态 | 关键输出 | 待办 |
| --- | --- | --- | --- | --- | --- |
| 主会话 | `01a2abc3-9a60-7d31-a375-5667a47e2c72` | 车辆模型、车型和算法集成 | 已完成，可恢复 | 14 自由度底盘参数统一由 YAML 配置。6 个车型的 18 组短仿真、旧 PPO 和 RARL 实验复跑结果与迁移前一致。PPO、SAC、TD3 在 `training/runners/` 和 `training/configs/` 中分别维护入口和配置 | 三种算法的长期收敛与同等采样预算对比尚未测试 |
| CleanRL 整理 agent | `01a2abeb-a57c-7fc2-ae33-871e8e715000` | 精简连续动作算法库 | 已完成，可恢复 | 删除 390 个无关上游文件，保留三个独立示例和 MIT 许可。SAC、TD3 通过 CPU/CUDA 训练与评估，独立示例和 wheel 通过验证 | MuJoCo 和录像可选功能尚未测试 |
| `base_env` | — | 14 自由度基础环境 | 已完成 | 批量仿真、物理动作、复位、积分和记录接入 | — |
| `fixed_circle` | — | 固定圆任务迁移 | 已完成 | 34 维观测、奖励、超时与局部复位 | — |
| `train_entry` | — | 固定圆 PPO 训练入口 | 已完成 | GPU 批量 PPO、权重兼容性校验和评估导出 | — |
| 主会话 | `01a2abc3-9a60-7d31-a375-5667a47e2c72` | 并行仿真工作台 | 已完成，可恢复 | PPO、SAC、TD3 的实时遥测、固定圆场景、环境检视、回报与 CSV，支持 SSH 端口转发 | 移线任务的工作台接入见下方记录 |
| 主会话 | `01a2abc3-9a60-7d31-a375-5667a47e2c72` | 实验输出与复现 | 已完成，可恢复 | 统一训练、评估和遥测目录，默认车型为 sport_sedan_ev，每次运行保存生效参数和实际车型配置 | — |
| 主会话 | `01a2abc3-9a60-7d31-a375-5667a47e2c72` | RARL 双策略与扰动注入 | 已完成，可恢复 | 19 维物理上限、时间常数、联开折减和回合恒定模式已接入。CPU/CUDA 已验证 8 种组合、局部复位、短训、评估与复跑 | 换车型时复核物理上限，长期收敛与鲁棒性待评估 |
| 主会话 | `01a2abc3-9a60-7d31-a375-5667a47e2c72` | 双移线与单移线任务集成 | 已完成，可恢复 | 两个任务接入四种算法、RARL 扰动、评估记录、参考路径绘图和工作台。CPU/CUDA 局部复位、成功与超时、浏览器场景和短训评估已验证 | 评估长期训练后的跟踪精度和成功率 |
| 主会话 | `01a2b314-8fd1-7613-b0dd-15f35b9251bc` | 移线与固定圆奖励 | 已完成，可恢复 | 移线改用单步位移并分段约束回正，固定圆按切向速度、侧偏和横摆一致性计分。8 项回归测试、6 车型 CPU/CUDA 仿真、四种算法短训及分项导出已验证 | 两轮 PPO 短训后移线仍越界，需长训评估成功率和漂移精度 |
| 主会话 | `01a2b314-8fd1-7613-b0dd-15f35b9251bc` | 训练可视化工作台改版 | 已完成，可恢复 | 分屏、奖励曲线、采样回看、深浅主题及小屏布局。演示按实际耗时和 dt 推进，车速由轨迹计算，支持 0.25× 至 4× 播放及按步数差回放。10 项 Python 测试和 `node --test tests/workbench_playback.mjs` 的 5 项测试通过。Chromium 验证三种场景计时、13 种宽度、PPO/RARL 遥测、重抽样、CSV 和旧快照。8765 重连见 workbench/README.md | 回放依赖浏览器已收到的快照，暂停期间的训练数据不会补录 |
| 主会话 | `01a2b506-a1b8-7391-beaf-e6a881dc0f39` | GitHub 版本同步 | 本地验证完成 | 12 月 27 日已同步 `26e9c6f`。12 月 30 日轨迹跟踪与回放版本通过 33 项 Python 测试和 5 项 Node.js 测试 | 推送目标为 `github/main` |
| 主会话 | `01a2b314-8fd1-7613-b0dd-15f35b9251bc` | 通用鲁棒轨迹跟踪 | 已完成，可恢复 | 四种时间尺度、异步拼接及三分支融合网络已接入。33 项 Python 和 5 项回放测试通过，四算法短训、评估和旧权重读取、CUDA 万车 RARL 一轮交替训练与评估通过 | 旧 80 维权重需重新训练，长期泛化与分扰动强度评估待做 |
