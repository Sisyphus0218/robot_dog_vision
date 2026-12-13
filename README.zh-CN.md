# 机器狗视觉

[English](README.md) | [简体中文](README.zh-CN.md)

一个机器狗视觉管线，包含目标人物注册与跟踪、人体姿态估计、三维位置估计和机器狗跟随控制。

## 安装

克隆仓库并进入项目目录。

```Shell
git clone https://github.com/Sisyphus0218/robot_dog_vision.git
cd robot_dog_vision
```

安装项目及其依赖。需要 Python 3.12 及以上版本和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

```Shell
uv sync
```

注意：默认安装的 PyTorch 使用 CUDA 12.6（`cu126`）。如需使用其他 [PyTorch 版本](https://pytorch.org/get-started/locally/)，请在安装前修改 `pyproject.toml` 中的 PyTorch 索引地址：

```TOML
[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/cu126" # 修改此链接
explicit = true
```

## 下载模型权重

下载默认模型权重：

```Shell
uv run python scripts/download_checkpoints.py
```

| 模型                           | 用途                                  | 来源        |
| ------------------------------ | ------------------------------------- | ----------- |
| YOLO26n-pose                   | 人体检测与姿态估计                    | Ultralytics |
| OSNet x0.5（在 MSMT17 上训练） | 外观特征提取，用于 BoxMOT 跟踪和 ReID | OSNet       |

默认将模型权重保存到 `checkpoints/`，并将模型权重路径写入 `.env`，供程序加载模型。

注意：您可以指定不同的模型版本和保存目录。例如，将 YOLO26s-pose 和 OSNet x0.25 下载到 `checkpoints/custom`：

```Shell
uv run python scripts/download_checkpoints.py --checkpoints_dir checkpoints/custom --yolo-pose yolo26s-pose --osnet osnet_x0_25
```

## 测试

输入视频和目标人物的参考图片，程序可以对目标进行人物跟随或姿态识别。

人物跟随：

```Shell
uv run python tests/test_video.py --video "PATH_TO_VIDEO" --image-dir "PATH_TO_TARGET_IMAGES" --output-dir "PATH_TO_RESULTS" --mode human_follow
```

姿态识别：

```Shell
uv run python tests/test_video.py --video "PATH_TO_VIDEO" --image-dir "PATH_TO_TARGET_IMAGES" --output-dir "PATH_TO_RESULTS" --mode pose_recognition
```

如果视频中只有一个人，可添加 `--no-reid`，无需通过 `--image-dir` 提供参考照片。此时，模型会在每帧画面中选择置信度最高的人作为跟踪目标。

```Shell
uv run python tests/test_video.py --video "PATH_TO_VIDEO" --output-dir "PATH_TO_RESULTS" --no-reid --mode pose_recognition
```

如需查看全部参数，请运行 `uv run python tests/test_video.py --help`。

处理结果保存到指定输出目录中的 `visualization.mp4`，视频中会显示目标人物的检测框、骨架和运行状态。

普通彩色视频不包含深度信息，因此只能测试人物检测、跟踪、指定人物匹配和姿态识别，无法测试依赖深度信息的三维跟随控制。如需测试深度相机，请参考 `tests/test_video.py` 编写代码。
