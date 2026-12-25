# 仓库协作约定

## 架构要点

- `xcar-simulation/IWDCarDynamics.py` 实现 14 自由度车辆动力学。输入为前轴转角（rad）、四轮扭矩（N·m）和四路主动悬架力（N），轮序为右前、左前、右后、左后。仿真状态为 24 维。`presets.yaml` 保存可选车型和物理执行器限幅。
- `xcar-simulation/gpu_vectorized_car_env.py` 负责批量仿真、动作限幅和积分。`envs/fixed_circle_iwd.py` 是已接入 14 自由度模型的任务，负责 34 维策略观测、奖励、终止与局部复位。训练器先读取终止步观测和超时标志，再复位完成行。
- `run.py` 是训练和评估入口。固定圆默认使用 14 自由度模型和 PPO，可用 `--algorithm {ppo,sac,td3}` 切换。`cleanrl/` 随主仓库发布，源自 CleanRL 上游提交 `fe8d8a0`。车辆算法在 `cleanrl/cleanrl/vehicle_*.py`，独立连续动作示例位于同一目录。策略动作以 `[-1, 1]` 表示，传入环境前乘一次车型的 `action_scale`。SAC 和 TD3 使用设备内回放，超时步以复位前观测计算目标值。平面模式由 `rl_games` 入口处理。
- `xcar-simulation/rollout_recording.py` 负责评估的 CSV 和 PTH 格式。`experiments/fixed_circle_iwd/plot.py` 读取命名信号并绘制轨迹、运动状态和悬架响应。

## 会话维护

- 同主题迭代、修 Bug 或依赖上文时，使用 `codex exec resume <session_id> "当前任务"`。独立新任务或现有上下文跑偏时，从仓库根目录用 `codex exec --json` 开新会话。
- 从 `thread.started` 事件的 `thread_id` 或本地 Codex 会话元数据记录真实 `session_id`。工具内任务名本身无法用于 CLI 恢复；没有可验证的 ID 时填 `—`。
- 派发、移交或完成时更新下表的状态、关键输出及待办。继续相同主题时更新原条目。表中保留最近一次能接续工作的会话和必要的完成记录。
- 查看发布用的算法目录变更使用 `git status --short -- cleanrl/`。本地若保留了 CleanRL 的独立 checkout，也可以用 `git -C cleanrl status --short` 查看相对上游的差异。

## Agent 台账

| Agent | `session_id` | 主题 | 状态 | 关键输出 | 待办 |
| --- | --- | --- | --- | --- | --- |
| 主会话 | `01a2abc3-9a60-7d31-a375-5667a47e2c72` | 车辆模型、车型和算法集成 | 已完成，可恢复 | 14 自由度链路、版本化日志、PPO/SAC/TD3 统一入口和权重复用路径。固定圆训练及评估冒烟通过 | 三种算法的长期收敛与同等采样预算对比尚未测试 |
| CleanRL 整理 agent | `01a2abeb-a57c-7fc2-ae33-871e8e715000` | 精简连续动作算法库 | 已完成，可恢复 | 删除 390 个无关上游文件，保留三个独立示例和 MIT 许可。SAC、TD3 通过 CPU/CUDA 训练与评估，独立示例和 wheel 通过验证 | MuJoCo 和录像可选功能尚未测试 |
| `base_env` | — | 14 自由度基础环境 | 已完成 | 批量仿真、物理动作、复位、积分和记录接入 | — |
| `fixed_circle` | — | 固定圆任务迁移 | 已完成 | 34 维观测、奖励、超时与局部复位 | — |
| `train_entry` | — | 固定圆 PPO 训练入口 | 已完成 | GPU 批量 PPO、权重兼容性校验和评估导出 | — |
