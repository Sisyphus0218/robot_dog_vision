# NK 动作识别与 SDK 接入说明

## 1. 本次完成范围

在上游 `91e61c0` 上接入实机测试过的动作规则，实现：

```text
DB3 彩色帧 / RealSense 彩色流
  → 上游 YOLO / 目标选择 / MediaPipe
  → 目标人体 bbox + 原图像素关键点
  → NK 动作判定、跨帧稳定、速度映射
  → VelocityCommand
  → 字典转换
  → 原 SDK 桥接器限速、定时发送、超时停止
```

本次入口仅运行 POSE_RECOGNITION。跟随分支保留，但没有伪造实测速度、没有实现实机跟随闭环，也没有动作切换模式。
彩色输入包装为 `RGBDFrame(depth_mm=None)`，足以执行姿态响应；后续跟随仍需对齐深度、相机标定/外参和真实速度反馈。

原 `/Projects/nk_pose` 和 `/Projects/nk_1009` 未修改；底层 SDK 不复制进此仓库、不修改协议。

## 2. 实机基准与复用

视觉基准：`Projects/tmp/nk_1009.zip`，内部根目录为 `nk_1009(1)`。
SDK 桥接基准：`Projects/tmp/nk_1009_sdk_update_20261011.tar.gz`，其14个文件此前已核对与 `/Projects/nk_1009` 完全一致。
底层 SDK：`Projects/tmp/python_sdk.zip`，包名 `yobotics_sdk_py`。

以下文件原样复制（逐字节一致）：

| 新仓库文件 | 基准来源 |
|---|---|
| `src/robot_dog_vision/pose/nk_actions/pose_recognizer.py` | ZIP 的 `pose_test/pose_recognizer.py` |
| `src/robot_dog_vision/pose/nk_actions/pose_stability.py` | ZIP 的 `pose_test/pose_stability.py` |
| `src/robot_dog_vision/pose/nk_actions/recognition_utils.py` | ZIP 的 `pose_test/recognition_utils.py` |
| `src/robot_dog_vision/pose/nk_actions/pose_command_mapper.py` | ZIP 的 `pose_test/pose_command_mapper.py` |
| `src/robot_dog_vision/robot/visualization.py` | ZIP 的 `pose_test/visualization.py` |
| `src/robot_dog_vision/robot/robot_control.py` | SDK 增量包的 `pose_test/robot_control.py` |
| `src/robot_dog_vision/robot/terminal_keys.py` | SDK 增量包的 `pose_test/terminal_keys.py` |
| `src/robot_dog_vision/source/nk_color_source.py` | SDK 增量包的 `pose_test/frame_source.py` |

保留135°指向角度阈值、0.45可见性门槛、0.55动作置信度、0.5秒静态确认和0.12秒短暂丢检容忍。
保留实机映射：交叉前进0.20 m/s，举手后退0.20 m/s，左右指向平移0.15 m/s，挥手零速度。
下蹲仍参与识别，但不映射运动；没有顺手删除检测规则或更改动作优先级。
源码中旧的“下蹲对应前进”注释未更改，以保持原样复制，实际映射以字典为准。
采用 SDK 包的相机实现，不混入本地另一份相机重试改动。

## 3. 修改了哪些已有文件（6个）

### `src/robot_dog_vision/robot_dog_vision.py`

- 新增 ActionAdapter 导入和 `enable_static_hold=True` 构造参数。
- 创建一个跨帧复用的适配器。
- 姿态分支将已有的 `target_bbox` 传入 `recognize_pose()`。
- `recognize_pose()` 增加可选 `target_bbox` 参数，将 TODO 替换为适配器调用。
- 传递目标 track ID，避免切换目标后继承另一人的已确认动作。
- `process_frame()` 输入和三元组输出形式不变，跟随分支不变。

### `src/robot_dog_vision/__init__.py`

延迟导入 `register`、`RobotDogVision` 和 `ControlMode`，保留原导出名称。
这样命令行帮助、动作单测和 SDK 工具无需先加载 YOLO/ReID 全部依赖。此改动不意味着运行完整视觉无需这些依赖。

### `src/robot_dog_vision/pose/__init__.py`

延迟导入 `Keypoint2D`、`PoseEstimator`，保持导出接口，用于让动作规则单测不依赖 MediaPipe 导入。

### `pyproject.toml`

只新增可选依赖组 `camera = [pyrealsense2]`、`db3 = [rosbags>=0.11.0]`。
没有覆盖原 Python、PyTorch、MediaPipe 版本要求和 cu126 软件源，没有直接混入旧 requirements。
SDK 从供应商本地包另行安装。2026-12-10 已同步 uv.lock，并配置本仓库 `.venv`；后续使用 `uv sync --inexact --extra db3 --extra camera` 保留额外安装的供应商 SDK/LCM。具体激活和测试步骤见 [ENV_SETUP.md](ENV_SETUP.md)。

### `README.md`

增加本文档入口，保留上游安装与视频测试说明。

### `.gitignore`

原先整个 `/tests` 被忽略。改为忽略其内容但允许新增的两个回归测试被版本管理，其余忽略规则保留。

## 4. 其他新增文件

| 文件 | 职责/与原版区别 |
|---|---|
| `pose/nk_actions/__init__.py` | 实机动作代码子包 |
| `pose/action_adapter.py` | 关键点格式、bbox、时间转换，调用动作识别并返回 VelocityCommand |
| `robot/__init__.py` | SDK 运行子包 |
| `robot/pipeline.py` | 将 RobotDogVision 包装成旧 runner 所需的 process_frame 返回结构 |
| `robot/runner.py` | 基于 SDK runner，换用新版视觉包装器、迁移导入路径，增加 device/image-dir 参数，绘制目标 bbox |
| 根目录 `run_robot.sh` | 设置 src 路径并启动入口；默认机器人 off，显式 live 才控制实机 |
| `tests/test_action_integration.py` | bbox/时间/稳定/目标切换/指令转换和限速测试 |
| `tests/test_nk_robot_control.py` | 复用原 SDK 26项测试，调整包路径和包装器名称 |
| 根目录 `NK_INTEGRATION.md` | 本文档 |

表中 `pose/`、`robot/` 均相对 `src/robot_dog_vision/`。连同第2节原样复制的8个文件，共新增17个文件。

没有修改上游 YOLO、ReID、MediaPipe 估计器、位置估计器、跟随控制器、速度数据类型和模型下载器。

## 5. 数据与行为差异

### bbox 与置信度

适配器使用上游目标框 `[x1,y1,x2,y2]`，不再使用实机旧代码的整图 bbox。
关键点也使用原图像素坐标。归一化公式仍为原代码：身体中心平移后除以身体尺度，尺度取躯干长、1.5倍肩宽、1.5倍髋宽和0.15倍bbox高度的最大值。
由于框来源变化，归一化数值可能改变；实机阈值先保持原样，需用样例评估。

新版关键点 confidence 为 `min(visibility,presence)`，适配为旧字段 visibility，未假造原 visibility。
新版裁剪图像的 IMAGE 模式与旧整图视频模式不完全相同，接入不保证逐帧动作与旧检测链路完全一致。

### 跨帧与失效

整个运行过程只创建一个 RobotDogVision，识别器跨帧复用；检测到不同的非空目标 track ID 时重建动作识别器，清除平滑、挥手历史和稳定状态。
没有姿态时仍调用识别器，保留原丢检容忍逻辑。
但 SDK 原有策略优先：`has_pose=False` 立即提交零速度，即便动作识别仍处在短暂容忍期间。

### 时钟与 SDK

视觉使用帧时间戳，毫秒转秒供静态确认使用；SDK 使用读取帧之前记录的 `time.monotonic()` 判断读帧+推理总耗时，二者不混用。
VelocityCommand 经 dataclasses.asdict 转成 SDK 接受的 vx/vy/wz/valid 字典。
SDK 最终限速、符号调整、故障检查、启动站立、退出趴下都复用原逻辑。
`--no-state-feedback` 关闭的是故障/状态超时检查，不会生成跟随所需的实测速度。

默认不注册目标、不启用 ReID，沿用上游最高置信度目标选择；传 `--image-dir` 注册后启用 ReID。
保持上游构造行为，当前即便关闭 ReID 仍解析 OSNET_PATH、导入相关依赖，因此仍需完整环境和模型路径。

## 6. 环境和启动方法

从仓库根目录运行。使用新版仓库的 Python 3.12+ 环境；不要直接套用旧 MediaPipe 0.10.21 requirements。
Jetson 的 ARM64/PyTorch/CUDA 组合尚未实机验证，需按实际 JetPack 配置；本次没有修改上游 CUDA 软件源。

在兼容上游依赖的环境中：

```bash
uv sync --extra db3 --extra camera
uv run python scripts/download_checkpoints.py
```

`.env` 需要 `YOLO_PATH`、`OSNET_PATH`、`MEDIAPIPE_PATH`。也可使用已准备好的模型并设置这些变量。
离线 DB3 不需要 camera extra；实时相机不需要 db3 extra。
live 需要安装你提供的底层 SDK，例如解压 python_sdk.zip 后，在同一环境执行：

```bash
python -m pip install /实际路径/python_sdk
```

SDK 所需 LCM 运行库按该包 README 配置。dry-run 不建立 SDK/LCM 网络连接；视觉模型仍然正常运行。

### 无实机：DB3视觉回放

从实机 ZIP 解压 `nk_1009(1)/test_data/20261008_171351.db3`，不要使用此前报损坏的同名本地副本。

```bash
PYTHONPATH=src python -m robot_dog_vision.robot.runner \
  --source db3 --input '/实际路径/20261008_171351.db3' \
  --device cpu --robot off --save-keypoints --max-frames 100
```

要验证 SDK 桥接但不连接机器狗：

```bash
PYTHONPATH=src python -m robot_dog_vision.robot.runner \
  --source db3 --input '/实际路径/20261008_171351.db3' \
  --device cpu --robot dry-run --max-vx 0.05 --max-vy 0.05 \
  --stand-seconds 0 --no-video
```

DB3 快速回放时视觉时间按录制时间推进，SDK发送按本地时间推进，不代表实机时序。
本机推理慢于默认0.5秒有效期时，SDK将指令标记过期；这是保留的有效期检查。

### 相机：只观察

```bash
bash run_robot.sh --serial 相机序列号 --device cuda --robot off --display
```

### 相机：实机姿态响应

```bash
bash run_robot.sh --serial 相机序列号 --device cuda --robot live \
  --stand-seconds 10 --stand-down-seconds 10 \
  --max-vx 0.05 --max-vy 0.05 --max-vyaw 0.10 --display --no-video
```

如部署现场明确选择不订阅状态，可追加旧版的 `--no-state-feedback`。默认仍要求状态。
`--image-dir /目标注册图片目录` 开启注册/ReID；不传则无需注册照片。
shell 使用当前 `python`，也可 `PYTHON_BIN=/环境/bin/python bash run_robot.sh ...`。
相机与 DB3 默认都保存视频；`--no-video` 才关闭。默认输出 `results/<DB3名称或实时会话时间>/`，包括 pose_result.mp4、predictions.jsonl 和可选 keypoints.jsonl。
同名 DB3 默认目录会复用，重复实验建议显式传不同的 `--output-dir`。
按2/q/Esc（窗口）或终端支持的退出键执行原 SDK 停止/趴下流程；Ctrl+C/SIGTERM 进入资源清理。

## 7. 验证与限制

已在 CPU 环境通过：

- 4项动作适配测试：人体bbox和秒时间转换、135°基准、静态确认/丢检容忍/目标变化、真实字典到SDK限速/无人体/过期停车、拒绝DB3 live。
- 26项迁移的 SDK 回归测试：使用 fake SDK，不发送实际硬件指令；包括故障、超时、退出、相机初始化异常与清理顺序。
- 实机ZIP样例全部509帧彩色图解码成功，估算约29.98 FPS。

复现：

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_action_integration.py
# SDK回归测试需要python_sdk源码可导入，但使用fake对象，不联网。
PYTHONPATH=src:/实际路径/python_sdk python -m unittest discover -s tests -p test_nk_robot_control.py
```

2026-12-10 已完成独立环境和三个模型配置，100帧 CPU 实际推理、30帧 CUDA/SDK dry-run、OSNet单次前向计算均通过；30项回归测试和依赖一致性检查通过。
实际回放发现姿态分支仍传递已从 recognize_pose 签名删除的 velocity_feedback，已只移除此处的多余关键字，跟随分支保持原样。
未验证相机、Jetson、实机动作或跟随闭环；环境测试通过不等于动作准确率已验证。
完整环境路径、已生成结果与后续命令见 [ENV_SETUP.md](ENV_SETUP.md)。
