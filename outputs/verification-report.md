# 实时视频 SDK 实现与验证报告

日期：2027-01-01

## 实现结果

本项目实现基于 FFmpeg 子进程和固定大小原始视频帧管道的实时采集 SDK，并提供基于同一 SDK 的 Ultralytics YOLO 实时目标检测 Demo。

主要模块：

- `realtime_video_sdk/config.py`：摄像头配置、RTSP URI 构造、连接与重连策略。
- `realtime_video_sdk/process.py`：跨平台子进程管理、异步 stderr、日志脱敏和安全停止。
- `realtime_video_sdk/frames.py`：BGR24、RGB24、NV12、YUV420P 帧处理及容量为 1 的最新帧槽。
- `realtime_video_sdk/session.py`：会话状态机、帧读取、看门狗、重连、统计和后台线程。
- `realtime_video_sdk/sdk.py`：SDK 生命周期和多会话管理。
- `realtime_video_sdk/yolo_demo.py`：最新帧取帧、YOLO 推理、OpenCV 实时显示、HUD 和截图。
- `tests/`：配置、帧、进程、会话和 YOLO Demo 单元测试。
- `examples/`：基础采集、识别工作线程和 YOLO 实时 Demo 示例。

## 自动验证

执行：

```powershell
python -B -m unittest discover -s tests -v
```

共 33 项自动化测试全部通过，覆盖 URI 凭据编码与脱敏、IPv6、帧格式、分片读取、最新帧覆盖、超时、会话状态、认证失败、断线重连、进程停止与 YOLO Demo 辅助逻辑。

## 真实摄像头与 YOLO Demo 验证

使用 RTSP 子码流进行实机验证：

- 子码流为 HEVC `640x360@25fps`，SDK 可持续稳定接收。
- BGR24 输出固定为 `640 * 360 * 3 = 691200` 字节/帧，图像正常无错位。
- NV12 输出固定为 `640 * 360 * 3 / 2 = 345600` 字节/帧。
- 使用 YOLO11s CPU 实时 Demo 运行 6 秒：处理 74 帧，平均推理约 80.3 ms，实际处理约 12.2 FPS。
- SDK 同期约 25 FPS 接收，并覆盖未消费旧帧，未出现历史帧积压。
- OpenCV 窗口可正常显示检测框和底部状态栏，状态栏不遮挡检测画面。
- 退出后会话状态为 `STOPPED`，未残留 FFmpeg 子进程。

## 安全边界

- 源码、测试、示例、配置和文档中不包含真实摄像头地址、账号密码、Token 或私钥。
- RTSP 凭据只从环境变量或终端交互输入读取，命令行不提供明文密码参数。
- RTSP URL 中的用户名和密码使用 URI 编码，日志、异常摘要和统计中对凭据做固定脱敏。
- FFmpeg 使用参数数组和 `shell=False` 启动，避免 shell 注入和命令拼接。
- `.gitignore` 排除本地工作目录、环境文件、私钥、证书和虚拟环境。
- 说明：RTSP URL 传递凭据时仍可能短暂出现在本机 FFmpeg 进程参数中；生产环境应使用专用低权限摄像头账号，并按需要切换到 libav/PyAV 或厂商设备 SDK。
