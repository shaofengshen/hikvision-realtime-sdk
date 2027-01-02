# 摄像头批量抓图与 YOLO 人数识别

这是一个按需运行的单程序：每次启动只读取一个 `camera-settings.json`，抓取其中所有已启用摄像头的当前画面，调用 YOLO26x 统计每张画面中的人数，生成 Excel、JSON、原图和标注图后退出。程序不常驻运行，也不在运行时读取 Excel 或 `.env`。

## 设置文件

默认设置文件是项目根目录的 `camera-settings.json`。仓库只保留不含真实凭据的 `camera-settings.example.json`；实际设置文件已被 Git 忽略。

每个摄像头使用一条独立记录，`ip`、`username`、`password` 均为必填项。即使多台摄像头的用户名和密码相同，也必须分别写在各自记录中；程序不提供全局账号、默认凭据或继承规则。

```json
{
  "cameras": [
    {
      "ip": "192.0.2.10",
      "name": "摄像头名称",
      "username": "该摄像头的用户名",
      "password": "该摄像头的密码",
      "enabled": true
    },
    {
      "ip": "192.0.2.11",
      "name": "另一台摄像头",
      "username": "该摄像头的用户名",
      "password": "该摄像头的密码",
      "enabled": true
    }
  ]
}
```

- `ip`、`username`、`password` 必填且不能为空。
- `name` 可省略，不会从其他摄像头继承。
- `enabled` 可省略，默认 `true`；设为 `false` 后该摄像头仍须有完整凭据，但运行时不会处理。
- 顶层只允许 `cameras`，单条记录只允许 `ip`、`name`、`username`、`password`、`enabled`。
- 重复 IP、无效 IP、缺少凭据或格式错误会在抓图前直接报错，并指出对应记录。

程序每次启动都会重新读取设置文件；修改后再次运行即可生效。密码只用于连接摄像头，不会写入日志、Excel 或 JSON 结果；报错和调试堆栈也会按已加载的密码做脱敏。

## 运行

在项目根目录执行：

```powershell
uv run --extra demo hikvision-camera-batch-yolo
```

也可以继续使用 `hikvision-camera-batch-yolo.cmd`，它等价于上面的 `uv run` 命令。

常用参数：

```powershell
# 小批量验证
uv run --extra demo hikvision-camera-batch-yolo --limit 3

# 只验证指定摄像头
uv run --extra demo hikvision-camera-batch-yolo --only-ip 172.25.220.42 --only-ip 172.25.220.77

# 指定其他设置文件
uv run --extra demo hikvision-camera-batch-yolo --config D:\data\camera-settings.json

# 使用快速 ISAPI 低分辨率模式
uv run --extra demo hikvision-camera-batch-yolo --capture-mode isapi

# 调整识别阈值
uv run --extra demo hikvision-camera-batch-yolo --conf 0.4 --iou 0.5
```

`--help` 可查看全部参数。

## 输出

每次运行在 `work/camera-batch-yolo/<时间>/` 下生成独立目录：

- `result.xlsx`：汇总页和摄像头结果页。有人的摄像头排在最前，并带抓图时间、人数、人体置信度、耗时和错误信息。
- `results.json`：包含参数、汇总、每台摄像头的人数、每个人体框的置信度与坐标。
- `snapshots/`：本次新抓取的原始 JPEG 图片。
- `annotated/`：叠加 YOLO 人体框和总人数的图片。
- 结果会记录设置文件路径、配置/启用/停用数量、每台摄像头的抓图方式、实际分辨率、抓图耗时、识别耗时及 ISAPI 回退原因。

抓图失败与识别结果为 0 人会分开记录。汇总中的“人体框合计”是各摄像头画面结果相加，重叠覆盖同一地点的摄像头可能重复统计同一个人。
低于 `0.45` 的检测结果会在“错误/提示”列标记为需要复核，并保留在结果中，便于结合标注图片判断。

## 默认识别设置

- 抓图模式：`auto`，优先 RTSP 主码流，连接失败时回退 ISAPI 快照。`--capture-mode rtsp` 可禁用回退，`--capture-mode isapi` 可切换到快速低分辨率模式。
- 抓图并发：`6`。多路 `2560×1440` H.265 主码流会占用较多 CPU 解码和网络资源。
- JPEG 质量：`95`；原图和标注图使用相同质量。
- 模型：项目现有的 `yolo26x_openvino_model`，已按矩形输入宽 `1280`、高 `736` 导出；旧的 `640×640` 模型保存在 `yolo26x_openvino_model_640`，可通过 `--model` 指定。没有 OpenVINO 目录时使用同目录的 `yolo26x.pt`。
- 设备：`auto`；检测到 OpenVINO GPU 时使用 `xpu`，否则回退到 CPU。
- 类别：COCO `person`，类别 ID 为 `0`。
- 输入尺寸：`1280×736`。命令行使用 `--imgsz 宽x高` 格式，默认 `--imgsz 1280x736`；宽和高必须是 32 的倍数，并与已导出模型的固定输入一致。
- 置信度：`0.40`。相比 `0.25`，可减少车间设备和阴影形成的人形误报。
- NMS IoU：`0.50`，用于抑制同一个人产生的重叠检测框。
- 后处理：YOLO26 采用无 NMS 的端到端输出，程序会按 `--iou` 再执行一次同类检测框去重，避免同一个人被重复计数。
- 抓图通道：`101`，即可见光主码流；双光谱/双通道设备也只取 `101`。

在本机 194 台摄像头的实测中，193 台常规设备的最高主码流为 `2560×1440`，1 台 JTT 设备为 `2592×1944`；有 8 台设备 RTSP 连接失败并回退为 `640×360` ISAPI 快照。使用 6 个并发抓图和静态 `1280×736` YOLO26x 模型时，完整批次共 183.32 秒，其中抓图 42.41 秒、模型预热与识别 140.70 秒，原始图和标注图合计约 372 MB。网络、摄像头连接数和主机负载变化时耗时会波动。

当前 `yolo26x_openvino_model` 固定为 `1280×736` 输入。相比旧的 `640×640` 模型，它保留了更多横向细节，有利于识别远处和边缘的小目标；全部识别仍需要使用与该固定输入尺寸一致的 OpenVINO 模型，不能只修改 `--imgsz` 而不重新导出。

YOLO 的结果表示单张画面中可见且被模型识别到的人。摄像头反光、人形图案、遮挡和密集人群仍可能造成误报或漏报。需要提高某个区域的准确率时，应结合 `annotated/` 图片调整 `--conf`，或为该摄像头增加固定忽略区域后重新评估。
