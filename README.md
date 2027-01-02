# 实时识别视频采集 SDK

本项目实现《海康摄像头实时识别 SDK 封装方案》的阶段 1 与阶段 2：以每路独立的 FFmpeg 子进程拉取 RTSP，在 stdout 上输出固定尺寸原始视频帧，通过容量为 1 的线程安全帧槽把最新画面交给识别线程。`ffplay` 不在自动识别链路中。

SDK 核心的 RTSP 采集链路零第三方依赖，支持 Windows 与 Linux，Python 版本要求 `>=3.10`。快照输出是可选能力，需要 `numpy` 与 `opencv-python`；ISAPI 抓帧适配器额外需要 `requests`。

## 项目结构

仓库按“SDK 核心”和“基于 SDK 的应用”分层，依赖方向固定为 `apps -> realtime_video_sdk`，SDK 核心不反向导入任何应用代码：

```text
realtime_video_sdk/   SDK 核心：RTSP 会话、ISAPI 抓帧适配器、帧槽、配置、错误与进程管理
apps/                 基于 SDK 公共 API 开发的功能入口
  yolo_demo.py        RTSP + YOLO 识别核心逻辑
  live_cli.py         单路海康 RTSP YOLO 启动入口
  multi_camera_yolo.py 多路 ISAPI + YOLO 实时识别入口
  entrance_counter.py 入口人员/车辆计数应用
  camera_batch_web.py 按需批量检测的本地网页控制台
examples/             直接调用 SDK 的最小示例
tests/                SDK 与应用的单元测试
```

应用只从 `realtime_video_sdk` 导入公开 API，不访问 SDK 私有模块；部署 SDK 核心时无需安装 YOLO、OpenCV、OpenVINO 或 `requests`。

应用模块与安装入口一一对应：

| 应用模块 | 控制台入口 | 可选依赖 | 用途 |
|---|---|---|---|
| `apps/yolo_demo.py` | `yolo-realtime-demo` | `demo` | 单路 RTSP + YOLO 识别与截图 |
| `apps/live_cli.py` | `hikvision-yolo-live` | `demo` | 单路海康 RTSP 实时识别包装入口 |
| `apps/multi_camera_yolo.py` | `hikvision-yolo-multi` | `demo` 或 `isapi` | 多路 ISAPI 抓帧 + 共享 YOLO 模型识别 |
| `apps/entrance_counter.py` | `hikvision-entrance-count` | `demo` | 入口人员/车辆通行计数 |
| `apps/camera_batch_yolo.py` | `hikvision-camera-batch-yolo` | `demo` | 读取独立设置文件、按需批量抓图并统计画面人数 |
| `apps/camera_batch_web.py` | `hikvision-camera-web` | `demo` | 在本地网页点击检测并展示本次有人的标注图 |

按需读取摄像头设置文件、批量抓图并运行 YOLO 的完整用法见 [docs/camera-batch-yolo.md](docs/camera-batch-yolo.md)。
本地网页巡检控制台的用法见 [docs/camera-batch-web.md](docs/camera-batch-web.md)。

## 工作流程

![海康实时视频采集 SDK 工作流程图](docs/hikvision-sdk-workflow.svg)

图中绿色为正常采集主链路，红色为故障分支，灰色为退避后的重试返回。调用方初始化 SDK 并启动 `CameraSession` 后台线程；后台线程启动独立的 FFmpeg 子进程，通过 RTSP 拉流、解码、缩放并输出 `rawvideo`；`FrameReader` 读满一帧后封装为 `Frame`，写入容量为 1 的最新帧槽；识别线程调用 `get_latest_frame()` 取走最新帧并推理。

推理较慢时，新帧会覆盖槽中尚未取走的旧帧，不会排队积压；已经取走的 `Frame` 使用独立、不可变的像素副本。FFmpeg 启动失败、认证失败、流路径错误或不支持的编码等永久错误直接进入 `FAILED`；连接超时、运行中无数据、管道错误或进程异常退出会按退避策略重连，重试次数用尽后同样进入 `FAILED`。

## 已实现能力

- `CameraConfig` / `RtspUriBuilder`：默认海康端口、通道、主/子码流路径，允许覆盖路径；用户名和密码按 URI userinfo 规则编码；日志使用固定掩码。
- `ProcessLauncher` / `ProcessHandle`：参数数组启动、无 shell、stdout/stderr 分离、stderr 异步读取、正常终止后超时强杀；Windows 使用无窗口子进程和 Job Object，Linux 使用独立进程组。
- `FrameReader`：跨任意管道分片重组完整帧，支持 `bgr24`、`rgb24`、`nv12`、`yuv420p`，检测短读、部分帧 EOF 和非法字节数。
- `LatestFrameSlot`：容量 1，未读旧帧被新帧覆盖并计入 `dropped_stale_frames`，消费后超时只返回 `None`，不会重复返回旧帧。
- `CameraSession`：完整状态机、认证/路径/编码等永久错误不重试、瞬时错误指数退避加抖动、连接与无数据双看门狗、重连后帧序号连续而 segment 递增。
- `IsapiSnapshotConfig` / `IsapiSnapshotSource`：可选 HTTP Digest ISAPI 抓帧源，提供与 `CameraSession` 一致的启动、等待、取最新帧、统计与关闭接口；OpenCV/NumPy 解码和后端依赖按需加载。
- 可观测性：状态、最近错误、读取/消费/覆盖帧数、字节数、当前/平均 FPS、最后收帧时间、重连次数、退出码和脱敏 stderr 摘要。
- 安全边界：FFmpeg 选项白名单、固定输出映射、不记录像素数据、不在异常或日志中输出密码。

## 快速验证

先确认 `ffmpeg` 在 `PATH` 中，或通过 `--ffmpeg` 指定可执行文件。

```powershell
$env:CAMERA_PASSWORD = '<camera-password>'
python -B -m realtime_video_sdk.cli `
  --host 192.0.2.10 `
  --username admin `
  --stream sub `
  --width 640 --height 360 `
  --pixel-format bgr24 `
  --duration 5 `
  --consumer-delay-ms 50 `
  --snapshot work\snapshot.jpg
```

不提供环境变量时，交互终端会安全提示输入密码。命令行有意不提供 `--password`，避免密码进入 shell 历史。

CLI 最终输出 JSON，其中 `statistics` 是停止前的统计快照，`final_state` 是回收后的状态。`--consumer-delay-ms` 可模拟慢推理，用来观察最新帧覆盖而不是队列积压。

## YOLO 实时识别 Demo

`yolo-realtime-demo` 位于 `apps/yolo_demo.py`，直接通过本 SDK 的 `CameraSession.get_latest_frame()` 取帧，不重复实现摄像头连接或帧队列。主线程取 SDK 返回的 `bgr24` 最新帧，完成 Ultralytics YOLO 推理并用 OpenCV 显示；推理较慢时由 SDK 覆盖未消费的旧帧，不会累积延迟。

Demo 依赖是可选依赖，不影响 SDK 核心包：

```powershell
uv sync --extra demo
```

用 PyTorch 模型在 CPU 上运行：

```powershell
$env:CAMERA_PASSWORD = '<camera-password>'
uv run --extra demo yolo-realtime-demo `
  --host 192.0.2.10 `
  --stream sub `
  --model D:\models\yolo11s.pt `
  --device cpu --imgsz 640 --conf 0.25
```

使用 Intel GPU 的 OpenVINO 单帧模型时，把模型目录和 `--device` 改为对应值：

```powershell
uv run --extra demo yolo-realtime-demo `
  --host 192.0.2.10 `
  --model D:\models\yolo11s_openvino_model `
  --device xpu --imgsz 640
```

OpenVINO 模型应按实时单帧输入重新导出（`batch=1`、`dynamic=True` 更便于复用不同输入尺寸）。已有的离线 `batch=8` 模型也能运行，但会按 8 帧批处理，延迟明显更高，不适合作为实时性能基线。

运行时按 `q` 或 `Esc` 退出，`p`/空格暂停，`s` 保存截图。无窗口自动验证示例：

```powershell
$env:CAMERA_PASSWORD = '<camera-password>'
uv run --extra demo yolo-realtime-demo `
  --host 192.0.2.10 --stream sub `
  --model D:\models\yolo11s.pt --device cpu `
  --classes 0 --duration 6 --no-display `
  --snapshot work\yolo-demo.jpg
```

标准输出在退出时给出 JSON 汇总，其中包含 YOLO 实际处理帧数/平均推理耗时、截图路径、脱敏后的摄像头配置，以及 SDK 的接收 FPS、过期丢帧数、重连次数和会话状态。密码只从 `CAMERA_HOST`、`CAMERA_USERNAME`、`CAMERA_PASSWORD` 或终端交互输入读取；命令行不提供明文密码参数，日志与汇总不输出密码。

## 一条命令开启实时检测

通过 `uv run` 启动实时检测：

```powershell
uv run --extra demo hikvision-yolo-live 192.0.2.10 admin '<camera-password>'
```

默认使用 `yolo11s_openvino_model`、`640x640`、副码流和 OpenVINO 集成 GPU（`xpu`）；没有可用 OpenVINO GPU 时自动回退 CPU。FFmpeg 会优先从 `PATH` 查找，其次使用 `imageio-ffmpeg` 自带的二进制。

命令行密码会出现在 shell 历史和进程参数中。需要更安全的输入方式时，省略密码，通过隐藏提示、`CAMERA_PASSWORD` 或标准输入传入：

```powershell
uv run --extra demo hikvision-yolo-live 192.0.2.10 admin
'<camera-password>' | uv run --extra demo hikvision-yolo-live 192.0.2.10 admin --password-stdin
```

窗口运行时按 `q` 或 `Esc` 退出、按 `p`/空格暂停、按 `s` 保存截图。可用 `--help` 查看端口、通道、模型、设备、输入尺寸和 `--no-display` 等可选参数。

## 多路 ISAPI + YOLO 实时识别

当部分摄像机 RTSP `SETUP` 异常、但 ISAPI 抓图可用时，`apps/multi_camera_yolo.py` 会为每台摄像机通过 `RealtimeVideoSDK.open_isapi_source()` 创建独立的 `IsapiSnapshotSource`，共享同一套 YOLO/OpenVINO 模型，并同时显示多个识别窗口。应用只调用 SDK 的启动、状态、取帧、统计和关闭接口；HTTP Digest、解码、重连与最新帧槽由 SDK 适配器负责。

```powershell
$env:CAMERA_PASSWORD = '<camera-password>'
uv run --extra demo hikvision-yolo-multi 192.0.2.100 192.0.2.101 `
  --stream sub --poll-fps 12 --snapshot-dir work\yolo-multi
```

默认用户名是 `admin`，也可通过 `--username` 或 `CAMERA_USERNAME` 指定。窗口运行时按 `q` 或 `Esc` 退出、按 `p`/空格暂停、按 `s` 为每路保存当前识别截图；`--no-display` 可用于无窗口验证，`--duration 8` 可在指定秒数后自动停止。

## Python API

```python
import os
import time

from realtime_video_sdk import (
    CameraConfig,
    PixelFormat,
    RealtimeVideoSDK,
    StreamType,
)


def consume_frame(frame) -> None:
    print(frame.sequence, frame.width, frame.height)


config = CameraConfig(
    device_id="gate-1",
    host="192.0.2.10",
    username="admin",
    password=os.environ["CAMERA_PASSWORD"],
    stream_type=StreamType.SUB,
    width=640,
    height=360,
    pixel_format=PixelFormat.BGR24,
)

sdk = RealtimeVideoSDK()
sdk.initialize()
session = sdk.open_session(config)

try:
    session.start()
    if not session.wait_until_streaming(timeout_s=10):
        raise RuntimeError(session.get_statistics().as_dict())

    while True:
        frame = session.get_latest_frame(timeout_ms=1000)
        if frame is None:
            continue

        # frame.pixel_buffer 是不可变的 bytes，可安全交给识别线程。
        # BGR24 形状为 (height, width, 3)。
        consume_frame(frame)
        time.sleep(0.05)
finally:
    print(session.get_statistics().as_dict())
    session.close()
    sdk.shutdown()
```

`get_latest_frame` 的语义是“取走当前最新且尚未消费的一帧”。推理耗时期间的新帧只保留最后一帧，被覆盖的帧计入 `dropped_stale_frames`。消费完一帧后，如果没有新帧到达，等待超时会返回 `None`，不会重复交付同一帧。

`Frame` 包含 `session_id`、`segment`、`sequence`、`width`、`height`、`pixel_format`、`stride`、`received_monotonic_ns` 和 `pixel_buffer`。`pixel_buffer` 是独立拥有的不可变副本，生命周期不受下一次管道读取影响。`received_monotonic_ns` 是 SDK 收齐一整帧时的单调时钟，不是摄像头原始 PTS。

更多示例见 `examples/basic_capture.py` 与 `examples/recognition_worker.py`。

### ISAPI 抓帧适配器

当 RTSP 不可用但 ISAPI 抓图接口正常时，可通过同一套 SDK 生命周期 API 取帧；该路径不调用 FFmpeg，也不需要先执行 `sdk.initialize()`：

```python
import os

from realtime_video_sdk import (
    IsapiSnapshotConfig,
    RealtimeVideoSDK,
    StreamType,
)

sdk = RealtimeVideoSDK()
source = sdk.open_isapi_source(
    IsapiSnapshotConfig(
        device_id="gate-2",
        host="192.0.2.101",
        username="admin",
        password=os.environ["CAMERA_PASSWORD"],
        stream_type=StreamType.SUB,
        poll_fps=12,
    )
)
try:
    source.start()
    if not source.wait_until_streaming(timeout_s=15):
        raise RuntimeError(source.get_statistics().as_dict())
    frame = source.get_latest_frame(timeout_ms=1000)
    if frame is not None:
        print(frame.sequence, frame.width, frame.height, frame.pixel_format.value)
finally:
    print(source.get_statistics().as_dict())
    source.close()
    sdk.shutdown()
```

`IsapiSnapshotSource` 与 `CameraSession` 一样提供 `start()`、`wait_until_streaming()`、`get_latest_frame()`、`get_statistics()` 和 `close()`。HTTP Digest 认证由 `requests` 的认证对象处理，密码不会拼入请求 URL、日志或统计；瞬时 HTTP/网络/解码错误按 `ReconnectPolicy` 重试，认证失败和路径不存在直接进入 `FAILED`。

## 帧格式

| 格式 | 单帧字节数 | stride | 说明 |
|---|---:|---:|---|
| `bgr24` | `width * height * 3` | `width * 3` | 可直接传给 OpenCV 默认图像路径 |
| `rgb24` | `width * height * 3` | `width * 3` | RGB 通道顺序 |
| `nv12` | `width * height * 3 // 2` | `width` | 宽高必须为偶数，Y 平面后接 UV |
| `yuv420p` | `width * height * 3 // 2` | `width` | 宽高必须为偶数，Y/U/V 平面顺序 |

FFmpeg 始终缩放到配置的固定宽高并在进入 stdout 前完成像素格式转换，因此管道中的每帧字节数恒定。

## 状态与错误

状态：`STOPPED`、`STARTING`、`CONNECTING`、`STREAMING`、`RECONNECTING`、`FAILED`、`STOPPING`。

统一错误码：`CONFIG_INVALID`、`FFMPEG_NOT_FOUND`、`FFMPEG_START_FAILED`、`NETWORK_UNREACHABLE`、`CONNECT_TIMEOUT`、`AUTH_FAILED`、`STREAM_PATH_NOT_FOUND`、`UNSUPPORTED_CODEC`、`NO_DATA_TIMEOUT`、`FRAME_SIZE_MISMATCH`、`PIPE_READ_FAILED`、`PROCESS_EXITED`、`RECONNECT_EXHAUSTED`。

认证失败、路径错误、不支持的编码和 FFmpeg 启动配置错误会直接进入 `FAILED`，避免触发账号锁定或无意义重试。网络中断、连接超时、无数据、管道错误和进程意外退出按 `ReconnectPolicy` 重连。连续稳定运行达到 `stable_reset_s` 后，连续失败计数和退避重新归零。

## 安全说明

- RTSP 凭据经 `urllib.parse.quote(..., safe="")` 完整编码，特殊字符不能改变 URI 结构。
- FFmpeg 使用参数数组和 `shell=False` 启动，不调用 shell。
- `extra_input_options` 只接受白名单键和受约束的值，调用方不能注入任意 FFmpeg 选项。
- FFmpeg stderr、错误摘要和统计信息都会替换 RTSP userinfo 及调用方提供的密码。
- ISAPI 凭据通过 HTTP Digest 认证对象传递，不写入请求 URL；异常摘要和统计会额外替换调用方提供的密码。
- 与方案原文一致：把凭据放入 RTSP URL 后，密码仍会出现在本机 FFmpeg 进程命令行中。应使用专用低权限摄像头账号、限制运行主机权限，并在需要彻底消除命令行凭据时切换到进程内 libav/PyAV 或设备 SDK。

## 测试

```powershell
python -B -m unittest discover -s tests -v
```

测试覆盖 URI 特殊字符与 IPv6、配置/选项白名单、四种帧格式长度、任意分片读取、部分帧 EOF、最新帧覆盖与超时语义、进程异步 stderr/停止、认证失败不重试、崩溃重连、连接看门狗、重连预算耗尽、多会话关闭、进程句柄回收，以及 ISAPI 配置校验、密码脱敏、SDK 取帧生命周期和认证失败处理。

在参考海康设备上的实测结果：

- 子码流 `102` 为 HEVC `640x360@25fps`，BGR24 运行 5 秒读取 103 帧；50 ms 慢消费者取到 46 帧，覆盖 56 个未处理旧帧，结束后无残留 FFmpeg 进程。
- 主码流 `101` 为 HEVC `2560x1440`，缩放为 `640x360 BGR24` 后正常取帧。
- 子码流 `NV12` 输出每帧 `345600` 字节，帧长与配置一致，主/子码流两个会话可并行运行。
- 验证快照画面、时间叠字和摄像头 OSD 均正常，说明颜色转换、尺寸缩放和帧边界正确。

## 设计边界

该 SDK 负责实时采集、背压、状态和恢复，不包含具体检测模型、录像、云台控制或跨语言绑定。YOLO、入口计数和多路识别应用统一放在 `apps/`，只通过 `realtime_video_sdk` 顶层公开 API 接入，并按模型吞吐主动跳帧。后续替换为 PyAV/libav、硬件解码或海康 HCNetSDK 时，可以保持 `CameraSession`、`IsapiSnapshotSource`、`Frame` 和公开统计语义不变。

