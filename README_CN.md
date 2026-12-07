# esp32-ir-finger-tracker

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> | <a href="README_JP.md">日本語</a>
</p>

基于超低成本 **ESP32-CAM / ESP32-S3-CAM** 红外/灰度单目摄像头，为 **Meta Quest 3** 等 VR 手柄打造的 DIY **类 Valve Index 四指独立追踪方案**（食指 / 中指 / 无名指 / 小指）。

> **60 秒克隆即跑** —— 仓库已内置冠军旗舰 **V6-MNV4-Medium**（`ONNX FP16 17.4 MB` + `Apple CoreML FP16 17.3 MB`）、纯 CPU 双手高速版 **V6-MNV3-Large**（`ONNX FP16 9.3 MB`）以及 5 秒红外测试视频，实时推理**完全不需要安装 PyTorch**。

![双手同屏实时追踪界面预览](assets/dual_live_preview.jpg)

---

## 核心亮点

- **官方盲测高精度（`E1` & `E2`，共 4,956 帧完全未见数据）**：
  - 平均弯曲误差 **`4.21° – 4.64°`**（相关系数 **`r = 0.959 – 0.960`**，无名指 `r = 0.9657`、小指 `r = 0.9628`）
  - 手指严重交错遮挡（Overlap）误差 **`4.68° – 4.84°`**，展指（Splay）**`7.31° – 8.81°`**
  - 实时输出 **4 维弯曲度（`curl01` / `curl_deg`）**、**12 维解耦单关节角度（`MCP / PIP / DIP`）** 以及 **3 维指间展指角（`splay_deg`）**
- **一模两用：支持单右手 / 单左手 / 左右手同屏双开**：
  - 仅用单个 **8.89M 参数**模型，左右手共享权重、各自维护独立 GRU 记忆状态与滤波参数；左手自动水平镜像输入并渲染真·解剖左手 3D 骨架（左右镜像一致性误差 **`0.000000°`**）。
- **零延迟、P0 稳态优化 & 跨平台智能路由（`--backend auto`）**：
  - **自动选优**：Apple Silicon 自动启用 **CoreML FP16 `V6-MNV4`**（`0.73–0.92 ms`，**1,080–1,370 FPS**）；独显自动走 **CUDA/DirectML FP16 `V6-MNV4`**；纯 CPU 双手模式自动路由至 **`V6-MNV3 ONNX FP16`**（`4.97 ms/手`，双手 **94–100 FPS**），彻底避开纯 CPU FP16 尾延迟。
  - **高弯曲展指门控 + 校准置信度**：C¹ 平滑展指门控将握拳万向节锁抖动直降 **37%–43%**（张手精度几乎无损 `<0.03°`）；温度标定 `sigma_deg`（`ECE 1.68° → 0.38°`）与逐指 `confidence` 实时通过 UDP JSON 广播。
- **V6 物理级抗换人 / 抗歪装增强**：
  - 加入 3D 透视倾角扰动、各向异性手指粗细拉伸、随机房间背景替换、方向运动模糊、红外反光光斑、ESP32 低码率伪影与 Model EMA。
- **开箱即用生态对接**：
  - 支持 **UDP JSON 实时推流**（`--udp 127.0.0.1:9000`），轻松接入 Unity / Unreal / VRChat OSC / SteamVR 驱动。
  - 附带锁定曝光、杜绝红外闪烁的 **ESP32-S3 / ESP32-CAM** 固件（`firmware/esp32_quest3_handcam/`）。

---

## 1 分钟极速试跑（零 PyTorch 依赖）

### 1. 安装极简运行依赖
```bash
pip install -r requirements.txt
```
*（Mac Apple Silicon 想跑 1,700+ FPS CoreML 加速，可选安装：`pip install coremltools`）*

### 2. 用内置 5 秒测试视频直接验装
```bash
# 单右手测试
python run_live.py --demo --hand right --loop

# 单左手测试（自动镜像 + 真·左手 3D 骨架）
python run_live.py --demo --hand left --loop

# 左右手同屏双开测试
python run_live.py --demo --dual --loop

# Mac Apple Silicon 极速 CoreML 模式（可与以上任意参数组合）
python run_live.py --demo --dual --loop --backend coreml
```

### 3. 接入真实 ESP32 红外摄像头 + UDP 推流
```bash
# 单左手接 ESP32
python run_live.py --hand left --source http://192.168.1.101:81/stream

# 左右手双 ESP32 同时追踪 + UDP 广播 JSON
python run_live.py --dual \
  --left_source  http://192.168.1.101:81/stream \
  --right_source http://192.168.1.102:81/stream \
  --udp 127.0.0.1:9000
```

另开终端测试接收 UDP JSON 数据：
```bash
python scripts/udp_receiver_demo.py --port 9000
```

### 实时窗口快捷键（试装调角度免重启）
| 按键 | 功能说明 |
| :---: | :--- |
| `l` | 循环切换**左手**镜像方向（`NONE / H-FLIP / V-FLIP / 180`） |
| `r` | 循环切换**右手**镜像方向（`NONE / H-FLIP / V-FLIP / 180`） |
| `f` | 单手模式下切换当前手镜像方向 |
| `t` | 旋转画面 `90°`（适配任意侧装/竖装 PCB 朝向） |
| `s` | 开关 `VelocityAdaptiveSpring` 速度自适应弹簧滤波 |
| `g` | 开关高弯曲展指角万向节锁门控（Curl-Gated Splay） |
| `Space` | 重置 GRU 时序隐藏状态 |
| `q` / `ESC` | 退出程序 |

> **安装对齐提示**：运行中按 `l` / `r` / `t`，将每只手的 IR 预览调成标准姿态——**手柄握把在左下角、指尖向右伸展（食指在下、小指在上）**即可。

---

## 模型架构（`Quest3HandV5Net`）

```mermaid
flowchart LR
    A["红外图像 (192x256)<br/>+ CoordConv (X, Y)"] --> B["MobileNetV4-Medium / MNV3-Large<br/>多尺度 FPN (24x32)"]
    B --> C["四指空间注意力池化<br/>(食 / 中 / 无名 / 小指)"]
    C --> D["4-Token Transformer<br/>手指遮挡交互模块"]
    D --> E["单帧视觉直出头<br/>(零因果滞后姿态)"]
    D --> F["2 层 dt-GRU<br/>(融合真实帧间隔 dt)"]
    E --> G["门控残差融合<br/>mu = vis + gate * delta_gru<br/>+ 不确定度 sigma"]
    F --> G
    G --> H["速度自适应弹簧滤波<br/>& 无万向节锁 3D 骨架"]
```

- **为什么放弃全局平均池化（GAP）？** 为食指、中指、无名指、小指分别学习一张专属空间注意力热力图，防止前排手指特征淹没被遮挡的后排无名指与小指。
- **为什么用视觉直连残差 + 门控 `dt-GRU`？** 纯 RNN/GRU 在快速动作时会引入 1~2 帧因果滞后；单帧视觉直出叠加门控时序修正，既能做到**快甩零拖影**，又能在短暂遮挡与 Wi-Fi 丢帧时保持丝滑记忆。
- **为什么专注四指而不强做大拇指？** Quest 3 手柄底装红外视角下，大拇指长期被握把和面板严重遮挡；专注纯净四指主干可彻底避免负迁移，把四指精度与稳定性推到极限。

---

## 官方盲测成绩（`E1` & `E2`）

基于 **25 段（66,492 帧）** 双视角（iPhone + Mac）**WiLoR** 3D 真值融合 + 硬件时间戳对齐数据训练，并在 **2 段完全未参与训练的盲测数据（`E1`、`E2` 共 4,956 帧）** 上严格评测：

| 模型 | 参数量 | `E1` 弯曲 MAE | `E1` 平均 `r` | `E1` 遮挡 | `E2` 弯曲 MAE | `E2` 平均 `r` | `E2` 遮挡 | CoreML (M4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V6-MNV4-Medium`（默认新王）** | **8.89M** | **4.64°** | **0.9591** | **4.84°** | **4.21°** | **0.9599** | **4.68°** | **0.92 ms (1081 FPS)** |
| `V6-MNV3-Large`（超轻量版） | 4.65M | 4.72° | 0.9571 | 4.81° | 4.82° | 0.9513 | 4.72° | 0.64 ms (1558 FPS) |
| `V5-MNV3-Large`（上代基线） | 4.65M | 4.96° | 0.9551 | 5.01° | 4.61° | 0.9529 | 5.40° | 0.56 ms (1780 FPS) |
| `V5-ConvNeXt-Atto` | 4.97M | 5.75° | 0.9370 | 6.13° | 6.04° | 0.9200 | 6.76° | — |

![官方盲测对比图](assets/showdown_benchmark.png)

### 四指空间注意力热力图 & 盲测逐帧实拍对比
| 四指空间注意力热力图（`E1`） | 纯净四指盲测瞬间对比（`E1/E2`） |
| :---: | :---: |
| ![四指空间注意力热力图](assets/attention_maps.jpg) | ![纯净四指盲测对比](assets/clean4_verify_strip.jpg) |

---

## 自行训练与模型导出

> **隐私说明**：本仓库**不包含**任何原始录制视频或训练数据集，仅开源训练代码、ESP32 固件、实时推理框架与已训练好的部署模型权重。

安装完整训练依赖：
```bash
pip install -r requirements-train.txt
```

使用 **V6 完整训练管线**（含 3D 透视/各向异性等物理域随机化与可选双向教师蒸馏，支持本地 GPU 或 Colab A100/H100，详见 `training/Quest3_Hand_V6_Colab_A100.ipynb`）：
```bash
python training/v6_distill_pipeline.py \
  --data_dir data/dataset_v5 \
  --out_dir checkpoints_v6 \
  --stage students \
  --student_epochs 18
```

或使用轻量本地单阶段训练脚本（`scripts/train.py`）：
```bash
python scripts/train.py \
  --data_dir data/dataset_v5 \
  --out_dir checkpoints_v5 \
  --backbone mobilenetv3_large_100 \
  --epochs 18
```

导出跨平台 **ONNX FP32/FP16** 与 **Apple CoreML FP16**：
```bash
python scripts/export_models.py \
  --ckpt checkpoints_v6/student_mnv4_medium.pt \
  --out_dir models \
  --tag v6_mnv4_medium
```
*（Linux / Windows 环境请加上 `--skip_coreml`。）*

---

## ESP32 红外摄像头固件

源码位于 [firmware/esp32_quest3_handcam/esp32_quest3_handcam.ino](firmware/esp32_quest3_handcam/esp32_quest3_handcam.ino)：
- 支持 **Seeed XIAO ESP32-S3 Sense** 与 **AI Thinker ESP32-CAM**
- 强制关闭自动曝光（`AEC=0`）与自动增益（`AGC=0`），开启灰度直出，彻底消除手指张合时的红外画面亮度抽动
- 同时提供 **HTTP MJPEG**（`http://<ESP32_IP>:81/stream`）和低延迟 **UDP 分片 JPEG** 推流，并支持 HTTP 在线微调曝光/补光（`/control?aec=260&gain=6&led=64`）

---

## 仓库目录结构

```text
esp32-ir-finger-tracker/
├── run_live.py                         # 零 PyTorch 实时追踪入口（右手 / 左手 / 双手 + 自动路由 + UDP）
├── quest3_hand/
│   ├── model.py                        # Quest3HandV5Net + ONNX / CoreML 导出封装
│   ├── filtering.py                    # P0 展指门控、sigma 温度标定与 VelocityAdaptiveSpring 滤波器
│   ├── kinematics.py                   # 有符号矢状面弯曲角、防万向节锁 3D FK 与渲染
│   └── augment.py                      # 红外前景分割与 GPU 域随机化增强
├── training/
│   ├── v6_distill_pipeline.py          # V6 训练、物理域随机化与双向教师蒸馏管线
│   ├── Quest3_Hand_V6_Colab_A100.ipynb # Google Colab A100 一键训练 Notebook
│   └── V6_H100_Resume.ipynb            # Colab H100 断点续训 Notebook
├── scripts/
│   ├── train.py                        # 轻量本地多目标训练脚本
│   ├── export_models.py                # ONNX FP32/FP16 与 Apple CoreML FP16 导出工具
│   ├── verify_p0_runtime.py            # P0 运行时自动化回归测试套件
│   └── udp_receiver_demo.py            # 极简 UDP JSON 客户端接收示例
├── firmware/
│   └── esp32_quest3_handcam/           # 锁定曝光无频闪 ESP32-S3 / ESP32-CAM 固件
├── models/
│   ├── quest3_hand_v6_mnv4_medium_fp16.onnx   # V6 旗舰 FP16 ONNX 权重（17.4 MB）
│   ├── quest3_hand_v6_mnv4_medium.mlpackage/  # V6 旗舰 Apple CoreML FP16 权重（17.3 MB）
│   ├── quest3_hand_v6_mnv3_large_fp16.onnx    # V6 纯 CPU 双手高速 FP16 ONNX 权重（9.3 MB）
│   └── quest3_hand_v6_mnv3_large.mlpackage/   # V6 超轻量 Apple CoreML FP16 权重（9.2 MB）
└── assets/                             # 效果预览图与内置 5 秒红外测试视频
```

## 致谢

特别感谢 **[@jerryhu07](https://github.com/jerryhu07)** 提出本项目的第一版原始构想，并提供了全部多视角与 ESP32 采集测试数据，为模型的训练与严格盲测评测奠定了基础。

## 开源协议

MIT License —— 详见 [LICENSE](LICENSE)。
