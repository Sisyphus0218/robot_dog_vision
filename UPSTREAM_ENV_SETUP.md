# upstream 独立环境（2026-12-10）

目录：`/data_1/jiangyiran/Projects/robot_dog_vision_upstream`。
本次只配置环境、权重和样例；未改动作规则或速度反馈逻辑，未暂存冲突、提交合并或推送。原 robot_dog_vision 环境未修改。

## 启用环境

```bash
cd /data_1/jiangyiran/Projects/robot_dog_vision_upstream
source .venv/bin/activate
python -c "import sys; print(sys.executable)"
```

Python 应指向此目录的 `.venv/bin/python`。项目已 editable 安装，无需指向原目录的 PYTHONPATH。

依赖按当前 pyproject.toml/uv.lock 安装，启用 db3 和 camera extras：Python 3.12.4、PyTorch 2.14.1+cu126、BoxMOT 26.0.0、Ultralytics 8.4.231、OpenCV 4.11.0.86。
另安装用户提供的 Yobotics SDK 1.1.1 和 LCM 1.5.3（普通安装，不依赖临时源码目录）。
此环境使用 YOLO-Pose，不需要旧 MediaPipe/torchreid 环境。

后续同步用 `uv sync --inexact --extra db3 --extra camera`，避免删掉另外安装的 SDK/LCM。当前是 x86_64 服务器环境，未验证 Jetson。

## 本地资源

- `checkpoints/yolo/yolo26n-pose.pt`：通过新仓库下载脚本下载。
- `checkpoints/osnet/osnet_x0_5_msmt17.pt`：从对照目录的已验证权重复制，原权重未改动。
- `.env`：脚本生成 CHECKPOINTS_DIR、YOLO_POSE_PATH、OSNET_PATH，均指向新目录。
- `inputs/20261008_171351.db3`：实机 ZIP 的有效样例副本，与对照目录有效副本 SHA256 一致。

## 初步验证

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -m robot_dog_vision.robot.runner \
  --source db3 --input inputs/20261008_171351.db3 \
  --device cpu --robot off --max-frames 10 --no-video \
  --output-dir results/my_environment_test
```

已执行同类10帧测试，结果位于 `results/environment_smoke_20261210/predictions.jsonl`。
YOLO-Pose、OSNet、BotSort加载成功，10帧均有姿态。`uv pip check` 检查100个包通过。
本次是环境/模型/数据加载验证，不等于完整动作准确率、模式切换、SDK dry-run 和实机测试已经完成。

模式行为保持现有代码：挥手进入跟随，双臂交叉退出并回到姿态识别模式。不处理缺失速度反馈问题。
合并仍处于未完成状态，尚未提交，禁止在测试确认前推送。
