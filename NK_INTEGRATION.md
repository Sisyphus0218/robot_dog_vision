# NK 姿态识别、RGB-D 与 SDK 接入说明

本文按 `integration/pose-sdk-rgbd` 当前实现整理，包含合并上游 `a017c91` 后的 YOLO-Pose 链路及连续挥手规则。

## 1. 当前链路与模式

```text
DB3 / RealSense：彩色图、对齐深度、相机内参
  → YOLO-Pose：人体 bbox 与 COCO 17 点
  → OSNet 外观特征 + BotSort 跟踪
  → 目标选择（可选注册身份匹配）
  → ActionAdapter → NK 姿态识别、稳定判定、动作映射
  → 按当前模式选择姿态速度或跟随速度
  → VelocityCommand → SDK 字典 → 限速、定时发送、过期停车
```

YOLO-Pose 和 OSNet 均支持通过 `--device cpu` 或 `--device cuda` 选择设备；`robot.runner` 默认 CPU。CPU 模式仍执行模型推理，并非跳过特征提取。

`RobotPosePipeline` 初始模式为 `POSE_RECOGNITION`；直接构造 `RobotDogVision` 的默认模式则是 `HUMAN_FOLLOW`。两种模式下都持续识别姿态：

- 有效 `wave`：进入 `HUMAN_FOLLOW`。
- 有效 `arms_cross`：退出跟随，进入 `POSE_RECOGNITION`。
- 模式变化当帧重置跟随控制器，输出有效零速度。
- 其余帧按当前模式选择速度，不叠加姿态速度与跟随速度。

跟随分支已接入，但不等于实机闭环已经验证。当前 PID 根据目标三维位置和帧时间戳计算速度指令，不依赖机器狗真实速度反馈；未使用的速度反馈类型和参数已移除。`--no-state-feedback` 只控制 SDK 状态订阅。

## 2. 代码来源与职责

动作规则最初来自实机 ZIP `Projects/tmp/nk_1009.zip`（内部 `nk_1009(1)`）；SDK 桥接与退出逻辑基于 `nk_1009_sdk_update_20261011.tar.gz`。这些代码随后经过 scale、映射、挥手及 RGB-D 整合，不能再称为全部原样复制。底层供应商 SDK 不复制进本仓库，也没有在这里修改通信协议。

下表路径除特别注明外相对 `src/robot_dog_vision/`：

| 文件/目录 | 当前职责及整合内容 |
|---|---|
| `robot_dog_vision.py` | 每帧检测跟踪、持续姿态识别、模式切换及速度选择；返回 bbox、pose、VelocityCommand |
| `pose/action_adapter.py` | 原图关键点、目标 bbox、时间戳和 track ID 转为 NK 规则输入；返回统一速度类型 |
| `pose/nk_actions/pose_recognizer.py` | 几何动作规则、scale 优先级、连续挥手判定、动作优先级 |
| `pose/nk_actions/recognition_utils.py` | 可见性、动作、挥手、静态稳定阈值及几何函数 |
| `pose/nk_actions/pose_stability.py` | 静态动作持续确认和短暂丢检容忍 |
| `pose/nk_actions/pose_command_mapper.py` | 稳定动作到速度的映射 |
| `pose/keypoints.py`、`pose/__init__.py` | 上游 COCO 关键点类型、构造函数及导出，不再导出 MediaPipe PoseEstimator |
| `robot/pipeline.py` | 创建并复用视觉实例，将 RGB-D 数据和内参传入，整理结果与相机坐标位置 |
| `robot/runner.py` | DB3/实时相机统一入口、SDK 模式、视频/日志输出及资源清理 |
| `robot/robot_control.py` | 供应商 SDK 适配、限速、发送周期、超时、起立与蹲下退出 |
| `robot/terminal_keys.py` | Linux 终端退出键处理 |
| `robot/visualization.py` | NK 结果画面绘制 |
| `source/nk_color_source.py` | DB3 与 RealSense RGB-D 数据读取、深度对齐及内参提供；名称保留 color，但不限于彩色 |
| `registration.py`、`feature/`、`tracking/` | 上游图片注册、OSNet 特征、BotSort 跟踪与目标身份匹配 |
| `__init__.py` | 延迟导入 register、RobotDogVision、ControlMode，减轻 CLI/离线单测导入依赖 |
| 根目录 `run_robot.sh` | 设置源码路径，以实时相机为默认源启动 runner，使用当前 python 或 PYTHON_BIN |
| 根目录 `pyproject.toml`、`uv.lock` | 新版依赖与锁文件，camera/db3 可选依赖；SDK 另行安装 |
| `tests/test_action_integration.py` | 动作适配、稳定、速度接口及挥手轨迹回归测试 |
| `tests/test_nk_robot_control.py` | SDK 控制逻辑回归测试 |
| `tests/test_db3_rgbd.py` | DB3 RGB-D 数据相关离线测试 |
| `tests/test_video.py` | 上游普通 RGB 视频测试入口，与 robot.runner 的输出格式不同 |

实际 NK 动作识别位于 `pose/nk_actions/pose_recognizer.py`。上游合并还涉及模型下载、跟踪、feature 包及跟随控制等文件；上表是当前职责说明，不是精确的历史新增文件计数。

## 3. 关键点、尺度与动作规则

### bbox、置信度与 scale

适配器使用目标人体框 `[x1,y1,x2,y2]`。关键点坐标为原图像素坐标，YOLO-Pose 的每点 confidence 映射为 NK 输入的 visibility 字段。

普通几何规则先平滑关键点，再做身体中心平移和尺度归一化。scale 按以下优先级选第一个有效值：

1. 肩部中点到髋部中点的躯干长度。
2. 肩宽 × 1.5。
3. 髋宽 × 1.5。
4. bbox 高度 × 0.15。
5. 无有效候选时使用 1.0。

关键点需满足相应可见性要求，尺度需有限且大于零；实际归一化还将 scale 下限设为 1.0。

### 稳定与映射

通用关键点可见性阈值 0.45，最低整体质量 0.35，动作融合置信度门槛 0.55；静态确认时间 0.3 秒，短暂丢检容忍 0.12 秒，指向角度门槛 135°。

融合优先级为 `squat → arms_cross → wave → raise_hand → point_left/point_right`；左右指向同时满足时拒识。以下是姿态模式的映射，单位为 m/s（vyaw 为 rad/s）：

| 动作 | vx / vy / vyaw | 模式作用 |
|---|---|---|
| squat | +0.20 / 0 / 0 | 无 |
| raise_hand | -0.20 / 0 / 0 | 无 |
| point_left | 0 / +0.15 / 0 | 无 |
| point_right | 0 / -0.15 / 0 | 无 |
| arms_cross | 0 / 0 / 0，有效 | 返回姿态模式 |
| wave | 0 / 0 / 0，有效 | 进入跟随模式 |
| unknown | 0 / 0 / 0，无效 | 无 |

### 连续挥手

不再混用最近 45 帧动作历史。左右手各自维护连续轨迹：

- 手腕和同侧肩部 confidence 均至少 0.60。
- 手腕高于肩部至少 0.15 × scale，连续 0.15 秒后开始记录。
- 完成两个方向相反的运动段，每段幅度至少 0.35 × scale，形成左→右→左或右→左→右。
- 记录后的往返耗时要求 0.40～2.50 秒；超时重新开始运动段记录。
- 低置信度、放下手、缺点、非递增时间戳、超过 0.12 秒的帧间隔或单帧相对位移超过 0.35 × scale，会清空该手轨迹。
- 同一段连续有效举手成功后只触发一次；这段轨迹使用开始时的固定尺度及原始手腕相对肩部坐标，避免 scale 变化产生虚假运动。

该规则依赖有效处理帧之间的时间间隔；实时推理太慢或跳帧会导致重置。挥手准备期间仍可能先识别为 raise_hand 并输出对应姿态指令。

### 跨帧状态

视觉实例和动作识别器跨帧复用；不同的非空 track ID 会触发识别器重建。无姿态时仍调用识别器，但 SDK 的 `has_pose=False` 会立即使输出归零，不因静态识别的短暂容忍而继续移动。

## 4. RGB-D、注册与控制边界

### 深度与标定

RealSense 同时开启彩色和深度流，使用 `rs.align(rs.stream.color)`，每帧执行对齐；深度转换为毫米，并读取对齐后的内参传入位置估计器。

DB3 按时间匹配最近深度帧，默认最大时间差 20ms；结合录制中的内参及深度到彩色的外参重投影到彩色坐标。缺少深度或没有及时匹配时可以返回无深度；该读取器的标定解析和重投影有格式限制，包括当前要求零畸变系数，不能保证任意 DB3 都兼容。

深度到彩色对齐与相机到机器狗外参不同。前者已经实现；后者在 `robot/pipeline.py` 中仍采用单位旋转和零平移，尚未做实机安装标定。当前不是统一包装为 `depth_mm=None`。

### 注册与跟踪

runner 不传 `--image-dir` 时，不做注册身份匹配，选择最高置信度目标；**OSNet 特征提取和 BotSort 跟踪仍运行**，仍需 OSNet 模型与依赖。

传 `--image-dir /人物照片目录` 后，启动时每张图选择最高置信度人体，裁剪并提取特征，建立注册记忆，启用目标身份匹配。照片应为同一个人且尽量单人；裁剪保存到输出目录的 `crops/`。无有效人体会报错。当前入口每次从照片重新注册，不提供实时按键注册或持久化特征加载参数。

### SDK 与时钟

视觉判定使用帧时间戳（毫秒转秒）；SDK 使用读帧前的 `time.monotonic()` 判断读取加推理是否过期，默认有效期 0.5 秒。DB3 回放不代表实机发送时序。

`VelocityCommand` 经 `dataclasses.asdict` 转为 vx/vy/vyaw/valid 字典。live 启动使用 RecoveryStand、等待、RLWalk；`--stand-only` 可保持起立零速度。`--no-state-feedback` 关闭 SDK 状态订阅、等待及相关故障/状态超时检查，与视觉 PID 的目标位置计算独立。

## 5. 环境与模型

在仓库根目录运行，使用新版独立环境，要求 Python 3.12+。不要沿用旧 MediaPipe requirements。当前项目 PyTorch 源是 cu126；新机器尤其 Jetson 的 ARM64、JetPack 和 GPU 依赖需单独验证，服务器 .venv 不应直接复制过去。

兼容当前依赖的平台可以执行：

```bash
uv sync --inexact --extra db3 --extra camera
source .venv/bin/activate
python scripts/download_checkpoints.py
```

当前模型为 YOLO26n-Pose 与 OSNet x0.5。`.env` 使用 `CHECKPOINTS_DIR`、`YOLO_POSE_PATH`、`OSNET_PATH`。

底层 SDK 来自供应商 `python_sdk.zip`。本地已安装版本的发行名为 `yobotics-sdk-y20w` 1.1.1，Python 导入名为 `yobotics_sdk_py`。在目标环境安装供应商源码，并按其说明配置 LCM：

```bash
python -m pip install /实际路径/python_sdk
python -c "import yobotics_sdk_py, lcm; print(yobotics_sdk_py.__file__)"
```

普通安装后不要求源码目录与项目并列；可编辑安装或 PYTHONPATH 引用则仍依赖源码位置。保留供应商原包供部署追溯。SDK/LCM 另行安装后，使用 `uv sync --inexact` 避免精确同步移除它们。

dry-run 不导入实际 SDK 控制分支，也不联网，所以通过 dry-run 不能证明 SDK 安装及狗端通信正常。环境记录见 [UPSTREAM_ENV_SETUP.md](UPSTREAM_ENV_SETUP.md)；其中早期 smoke test 记录不代表当前全部验收范围。

## 6. 运行命令

以下均为 Bash，在项目根目录激活 `.venv` 后执行。GPU 已配置时可将 `--device cpu` 替换为 `--device cuda`。

### 完整 DB3 与 SDK dry-run

有效样例为实机 ZIP 中 `nk_1009(1)/test_data/20261008_171351.db3`，本机已复制到 `inputs/20261008_171351.db3`。

```bash
python -m robot_dog_vision.robot.runner \
  --source db3 --input inputs/20261008_171351.db3 \
  --device cpu --robot dry-run --stand-seconds 0 \
  --max-frames 0 --save-keypoints \
  --output-dir results/db3_test
```

`--max-frames 0` 表示跑完整素材；仅视觉测试用 `--robot off`。DB3 禁止 `--robot live`。

### RealSense 只观察或 dry-run

```bash
python -m robot_dog_vision.robot.runner \
  --source camera --serial 实际相机序列号 \
  --width 640 --height 480 --fps 30 \
  --device cuda --robot off --display \
  --output-dir results/camera_test
```

只有一台相机可省略 serial；无桌面时去掉 display。验证控制桥接但不联网时，改为 `--robot dry-run --no-state-feedback`。需要指定注册人物时添加 `--image-dir /人物照片目录`。

### RealSense 实际控制

先准备匹配的狗端程序、SDK 和 LCM 地址。以下命令会实际发送起立与运动指令；此例沿用无状态回传方案及低速限幅：

```bash
export YOBOTICS_LCM_URL='udpm://239.255.76.67:7667?ttl=255'
python -m robot_dog_vision.robot.runner \
  --source camera --device cuda --robot live --no-state-feedback \
  --stand-seconds 10 --stand-down-seconds 10 \
  --max-vx 0.05 --max-vy 0.05 --max-vyaw 0.10 \
  --display --output-dir results/camera_live
```

LCM 地址必须与实际狗端一致。按终端 2/q 或显示窗口退出键请求 StandDown，维持零速度等待后退出；无状态回传时不确认实际姿态。Ctrl+C 清零退出，不等同于主动蹲下。避免遥控器同时发指令。

也可用 `bash run_robot.sh ...`，该脚本预设 `--source camera`。默认机器人 off，只有显式 live 才控制实机。

### 输出

runner 默认保存 `pose_result.mp4`、`predictions.jsonl`；加 `--save-keypoints` 保存 `keypoints.jsonl`。`--no-video` 只关闭视频，不关闭识别日志。日志含动作、模式、相机坐标位置、速度和 SDK 输出快照。重复实验使用不同 output-dir，避免覆盖结果。

### 普通 RGB 视频

```bash
python tests/test_video.py \
  --video /实际路径/test.mp4 \
  --image-dir /实际路径/人物照片目录 \
  --output-dir results/rgb_video_test \
  --device cpu --reid
```

此入口仍先注册照片，甚至 `--no-reid` 也需要有效 image-dir。输出 `visualization.mp4`，主要绘制人体框、骨架、跟踪状态，终端打印速度；不提供 runner 同款动作/模式日志与 SDK dry-run。内部调用 RobotDogVision 会执行姿态逻辑，但缺少深度，不能验证真实三维跟随。此入口不构造或传入机器狗速度反馈。

## 7. 已验证与尚未验证

2026-12-10 连续挥手修改后的验证记录：

- 动作适配与挥手轨迹测试 7 项通过；SDK 控制回归测试 26 项通过。
- 完整 DB3 CPU + SDK dry-run 处理 509 帧，视频解码及关键点记录均为 509 帧，SDK 模拟输出没有报错。
- 结果目录为 `results/db3_wave_continuous_20261210`。对照 `results/db3_full_dryrun_20261210`，wave 输出帧数从 49 降为 0，错误进入跟随的次数从 1 降为 0。
- 这次没有传 image-dir，因此验证了模型推理、特征提取、跟踪和动作链路，未验证照片注册指定人物的效果。

上述是特定版本与样例的记录，不代表后续修改自动通过。复现离线测试：

```bash
python -B -m unittest discover -s tests -p test_action_integration.py
python -B -m unittest discover -s tests -p test_nk_robot_control.py
python -B -m unittest discover -s tests -p test_db3_rgbd.py
```

真实挥手召回率与“挥手进入→交叉退出”的完整实拍验证仍待补充；当前样例无误触发不代表所有动作准确。尚未完成新机器 Jetson 部署、实时相机性能、SDK 实机动作方向和真实跟随闭环验收。深度对齐已经存在，不应将它再列为尚未实现；相机到机器狗外参仍是假设值，当前 PID 不依赖机器狗速度反馈。
