# GestureLab：手部识别与 AmazingHand Enhanced 仿真

用普通 RGB 摄像头估计人手 21 点，在官方 Pollen Robotics 四指模型里随动。本项目**只做本机仿真**，没有舵机控制、串口驱动或真机部署。相机画面在实时模式仅本地显示，默认不录制、不上传；仓库不含人的视频、图像或标定数据。

![AmazingHand Enhanced 仿真：张开到握紧，再回张开](media/thumb-grasp-sim.gif)

纯 MuJoCo 仿真，无真人照片、视频与实际电机；动画制作及 Pollen Robotics 原模型署名见 [素材说明](media/ATTRIBUTION.md)。

## 从干净目录恢复（Windows，Python 3.11）

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，通过 PowerShell 在仓库根目录运行：

```powershell
uv venv --python 3.11 .venv
uv pip sync requirements.lock --python .venv/Scripts/python.exe
.\.venv\Scripts\python.exe launch.py bootstrap
.\.venv\Scripts\python.exe launch.py bootstrap --verify-local
```

安装锁是 HUYA Windows x64 当时的完整 Python 环境快照；从官方 PyPI 获取。一般只需 CPU；首次生成四份可达网格要等一会儿。恢复脚本按固定 URL、哈希获取 MediaPipe 与公开示例以及官方模型，生成工作空间和合成参考。脚本不打开摄像头、不上传文件。网络/内容变更时校验失败，避免换用未知权重。需要 RTMPose/RTMW 的额外 ONNX 权重可加 `--rtmpose`（会下载更大的公开文件）。其他权重的来源已在 `sources.lock.json` 记录，默认不下载未确认许可的可选模型。该锁同时保留研究机的上游版本与资源参考，`verify.py` 为有全部可选模型时的历史校验入口。

## 当前推荐版本

| 入口 | 用途 |
|---|---|
| `AmazingHand-Stable-Root-Sway.cmd` | 最新实时版：RGB / 掌系骨架 / 仿真手，拇指根部检测侧摆，内扣保留自然靠掌和关节角两类证据。 |
| `AmazingHand-Stable-Root-Sway.cmd --demo` | 同界面，不开相机，只跑来自公开来源的样图。 |
| `AmazingHand-Thumb-Range.cmd` | 无相机。当前设定的内扣、左右摇与组合模型行程，按 1 / 2 / 3 切，T 切张掌/三指握住。 |
| `AmazingHand-Thumb-Natural-AB.cmd` | 无相机。同一合成动作对比旧版与新增自然内扣。 |
| `AmazingHand-Thumb-Natural.cmd` | 上一版回退入口：保留原多段平均 SWAY，用于对照。 |
| `AmazingHand-Bend-Diag.cmd --demo` | 同帧比较 2D 与估计 3D 的手指角，T 切 2D 骨架。 |
| `Start.cmd` / `Camera.cmd` | 图片实验室 / 初版摄像头识别，Camera 的 1/2 可切 MediaPipe/RTMPose（后者先恢复可选权重）。 |

同一时间只开一个实时相机窗口，Q / Esc 退出。用手腕固定、只入镜一只手来减少选择歧义。拖第二/三栏共同转视角，0 回掌心正面，M 仅镜像两个显示栏，不反输入或左右手识别。

### 拇指侧摆标定

1. 在一只手的自然中间位按 **C**。
2. 摆到舒服的外端，按 **[**；再摆到舒服的内端，按 **]**。不到约 5° 的角差会被拒绝，避免把抖动放大。
3. 底栏小写 `sway …d` 是相对中性的识别角，大写 **SWAY** 是当前应用到仿真的百分比。**GRIP** 是内扣，非另外三指的握拳量。U 只反转侧摆符号并清掉两端；每只手单独标定，关闭窗口后重设。

**INPUT MAX** 指输入已出当前标定范围，不是实物极限。**ROOT VIEW HOLD** 指根段几乎沿掌轴、侧向看不清，只保持上次可靠侧摆；整个手丢失会冻结。手部 3D 是单目模型估算，不是摄像头测得真深度。当前仿真纯侧摆约 23 mm 总程；合成试验的外壳间隙和闭链验证不代表已完成实物碰撞测试。

## 验收复跑

```powershell
.\.venv\Scripts\python.exe launch.py test_sway_root
.\.venv\Scripts\python.exe launch.py test_thumb_natural
.\.venv\Scripts\python.exe launch.py test_palm_view_align
.\.venv\Scripts\python.exe launch.py test_grip_arc
.\.venv\Scripts\python.exe launch.py stable_root_view --check
```

这些运行使用合成点或随脚本可校验取回的公开图片。前三指保持、左右/旋转、翻转投影、末端因过极点返回、连续动中途反向、根方向看不清保持等均有独立测试；结果属于本机仿真，不代表实机通过或所有摄像机视角都精确。历史版本及排查见 [迭代与排查记录](docs/EVOLUTION.md)，第三方许可见 [上游来源和许可](docs/UPSTREAM.md)。

## 目录结构

- src/：主仿真、识别和坐标转换。
- experiments/：[历史实验与启动入口](docs/EXPERIMENTS.md)。
- tests/ 与 tools/：离线回归和恢复/生成工具。
- docs/、manifests/、media/：文档、哈希清单、仅公开许可的仿真演示。

## 数据规则

不要提交 `assets/`、`models/`、`upstream/`、`results/`、`wheels/`、虚拟环境、缓存、日志或任何真人数据。仓库本身只含项目源码、哈希/URL 清单和文档。