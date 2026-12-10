# 当前服务器环境配置与验证（2026-12-10）

## 环境位置

仓库：`/data_1/jiangyiran/Projects/robot_dog_vision`

独立环境：仓库下 `.venv`。没有在 conda base 或原 nk_pose 环境内安装/替换依赖。
本配置针对当前 x86_64 NVIDIA 服务器，不是 Jetson ARM64 的安装保证。

| 组件 | 已安装版本 |
|---|---|
| Python | 3.12.4 |
| PyTorch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| MediaPipe | 1.1.0 |
| Ultralytics | 8.4.229 |
| torchreid | 0.2.5 |
| NumPy | 2.5.5 |
| OpenCV | 5.1.0 |
| rosbags | 0.11.11 |
| pyrealsense2 | 2.59.2.11152 |
| Yobotics SDK | 1.1.1，来自用户提供的 python_sdk.zip |
| LCM Python | 1.5.3 |

依赖通过 `uv sync --extra db3 --extra camera` 安装并更新 uv.lock，SDK/LCM 通过 `uv pip install --python .venv/bin/python ...` 额外安装。
SDK 为正常安装，不是依赖临时源码路径的 editable 安装。
以后同步时用 `uv sync --inexact --extra db3 --extra camera`，避免 uv 精确同步删除额外安装的 SDK/LCM。
若使用 uv run，也应保留这两个 extra 并使用 --inexact；日常测试直接激活 .venv 后用 python 即可。

## 使用方法

```bash
cd /data_1/jiangyiran/Projects/robot_dog_vision
source .venv/bin/activate
python -c "import sys; print(sys.executable)"
```

应输出仓库 `.venv/bin/python`，不要继续使用 base 的 python。
也可以不激活，直接使用 `.venv/bin/python`。
项目已 editable 安装，不再必须设置 PYTHONPATH=src。

## 模型和样例

三个真实模型已下载到 `checkpoints/`，`.env` 已设置 YOLO_PATH、OSNET_PATH、MEDIAPIPE_PATH：

- YOLO26n；
- OSNet x0.5 MSMT17；
- MediaPipe Pose Landmarker Full。

实机 ZIP 的 DB3 已复制到 `inputs/20261008_171351.db3`，不再依赖 /tmp。
旧 `nk_pose/nk_1009/test_data` 中报损坏的同名副本没有覆盖。
权重、.env、样例、虚拟环境和结果不提交 Git。

## CPU 初步测试

```bash
cd /data_1/jiangyiran/Projects/robot_dog_vision
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -m robot_dog_vision.robot.runner \
  --source db3 --input inputs/20261008_171351.db3 \
  --device cpu --robot off --max-frames 100 --save-keypoints \
  --output-dir results/my_cpu_test
```

无图形桌面时不要添加 --display。默认保存标注视频，可通过 --no-video 关闭。

## GPU + SDK dry-run

验证时用了空闲4号GPU。重新运行前先查看 nvidia-smi，根据当时占用选择GPU，不能认为4号卡一直空闲。

```bash
CUDA_VISIBLE_DEVICES=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
python -m robot_dog_vision.robot.runner \
  --source db3 --input inputs/20261008_171351.db3 \
  --device cuda --robot dry-run --stand-seconds 0 \
  --max-frames 30 --no-video --output-dir results/my_cuda_test
```

dry-run 不连接机器狗。--device cuda 加速 YOLO/ReID；MediaPipe 仍使用上游默认 CPU delegate。
离线回放不等同实机控制测试，30帧短测试也不是稳定吞吐量基准。

## 实际验证结果

- `uv pip check --python .venv/bin/python`：96个包依赖兼容。
- 4项动作适配测试 + 26项SDK回归测试：全部通过。
- CUDA 张量计算：RTX 3090上成功。
- CPU回放100帧：100帧有姿态，生成视频、predictions.jsonl、keypoints.jsonl；平均视觉处理约171ms/帧。
- GPU回放30帧 + SDK dry-run：30帧有姿态，正常退出，SDK error=None；包含初始化的平均视觉处理约146ms/帧。
- OSNet真实权重前向计算：输出(1,512)，数值有效。

CPU结果：`results/env_check_cpu_20261210/`。
GPU结果：`results/env_check_cuda_dryrun_20261210/`。
这些检查证明环境和调用链可运行，不证明每个动作的准确率或机器狗响应已验证。

## 配置期间改动

- 新建独立 .venv，安装新版依赖、供应商SDK和LCM。
- 更新 uv.lock，下载 checkpoints，生成 .env，保存已验证样例到 inputs。
- 修复 robot_dog_vision.py 姿态分支调用处的一行多余 velocity_feedback 参数：当前 recognize_pose 已无此参数，原调用会 TypeError。没有改跟随分支和动作阈值。
- 更新 NK_INTEGRATION.md 的环境状态，新增本文档。

`Cython evaluation unavailable` 来自 torchreid 的评估加速组件，不妨碍本次特征提取推理；本次真实OSNet前向已验证。
测试未连接相机或机器狗，没有验证 Jetson 平台、实际运动、反馈坐标系或跟随闭环。
