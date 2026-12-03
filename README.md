# esp32-ir-finger-tracker

<p align="center">
  <b>English</b> | <a href="README_CN.md">简体中文</a> | <a href="README_JP.md">日本語</a>
</p>

DIY **Valve Index–style 4-finger tracking** (Index / Middle / Ring / Pinky) for VR controllers (**Meta Quest 3**) using a low-cost **ESP32-CAM / ESP32-S3-CAM** monochrome/IR camera.

> **Clone & Run in 60 seconds** — Pre-trained **ONNX FP16** (`9.3 MB`) and **Apple CoreML FP16** (`9.2 MB`) weights + a 5-second IR sample clip are included. **Zero PyTorch dependency** required for live inference.

![Dual-Hand Live Tracking Preview](assets/dual_live_preview.jpg)

---

## Highlights

- **High Accuracy on Unseen Official Holdout (`E1` & `E2`, 4,956 frames)**:
  - Mean curl MAE **`4.61° – 4.96°`** (`r = 0.953 – 0.955`)
  - Heavy finger overlap / occlusion MAE **`5.01° – 5.40°`**, fast flicks **`5.60°`**
  - Outputs **4D curl (`curl01` / `curl_deg`)**, **12D decoupled joint angles (`MCP / PIP / DIP`)**, and **3D inter-finger splay (`splay_deg`)**
- **Single-Model Right / Left / Dual-Hand Support**:
  - One shared **4.65M-param** model runs Right hand, Left hand (auto-mirrored IR input + true anatomical Left 3D skeleton, `0.000000°` parity error), or **Dual-Hand live simultaneously** with independent per-hand GRU memory.
- **Zero-Lag & Ultra-Fast**:
  - **ONNX FP16 (CPU, Win/Mac/Linux)**: `~4.5 ms` (**~220 FPS** single-hand / **~110 FPS** dual-hand)
  - **Apple CoreML FP16 (M4)**: `0.56 ms` per hand (**~890 FPS** dual-hand)
- **Plug-and-Play Ecosystem Integration**:
  - Real-time **UDP JSON** streaming (`--udp 127.0.0.1:9000`) for Unity, Unreal, VRChat OSC, and SteamVR drivers.
  - Lock-exposure, zero-flicker **ESP32-S3 / ESP32-CAM** firmware included (`firmware/esp32_quest3_handcam/`).

---

## Quick Start (Zero PyTorch)

### 1. Install minimal runtime dependencies
```bash
pip install -r requirements.txt
```
*(Optional on Apple Silicon Macs for 1,700+ FPS CoreML backend: `pip install coremltools`)*

### 2. Run built-in 5-second demo immediately
```bash
# Single Right Hand
python run_live.py --demo --hand right --loop

# Single Left Hand (auto-mirrored IR + anatomical Left 3D skeleton)
python run_live.py --demo --hand left --loop

# Dual-Hand Simultaneous Tracking (Left + Right)
python run_live.py --demo --dual --loop

# macOS Apple Silicon ultra-fast CoreML mode (combine with any flags above)
python run_live.py --demo --dual --loop --backend coreml
```

### 3. Connect live ESP32 IR cameras + UDP streaming
```bash
# Single Left ESP32 camera
python run_live.py --hand left --source http://192.168.1.101:81/stream

# Dual ESP32 cameras (Left + Right) + broadcast JSON over UDP
python run_live.py --dual \
  --left_source  http://192.168.1.101:81/stream \
  --right_source http://192.168.1.102:81/stream \
  --udp 127.0.0.1:9000
```

Test receiving UDP JSON in another terminal:
```bash
python scripts/udp_receiver_demo.py --port 9000
```

### Live Window Hotkeys
| Key | Action |
| :---: | :--- |
| `l` | Cycle **Left** hand mirror mode (`NONE / H-FLIP / V-FLIP / 180`) |
| `r` | Cycle **Right** hand mirror mode (`NONE / H-FLIP / V-FLIP / 180`) |
| `f` | Cycle mirror mode in single-hand mode |
| `t` | Rotate camera orientation by `90°` increments (matches any PCB mounting angle) |
| `s` | Toggle `VelocityAdaptiveSpring` smoothing |
| `Space` | Reset GRU hidden state |
| `q` / `ESC` | Quit |

> **Mounting tip**: Align each hand's IR preview using `l` / `r` / `t` so the controller handle sits at the **bottom-left** and fingertips extend to the **right** (Index at bottom, Pinky at top).

---

## Architecture (`Quest3HandV5Net`)

```mermaid
flowchart LR
    A["IR Frame (192x256)<br/>+ CoordConv (X, Y)"] --> B["MobileNetV3-Large<br/>Multi-Scale FPN (24x32)"]
    B --> C["4-Finger Spatial Attention<br/>(Index / Middle / Ring / Pinky)"]
    C --> D["4-Token Transformer<br/>FingerInteractionBlock"]
    D --> E["Visual-Direct Head<br/>(Zero-Lag Raw Pose)"]
    D --> F["2-Layer dt-GRU<br/>(+ Real Frame dt)"]
    E --> G["Gated Residual Fusion<br/>mu = vis + gate * delta_gru<br/>+ Uncertainty sigma"]
    F --> G
    G --> H["Velocity-Adaptive Spring<br/>& Clean 4-Finger 3D FK"]
```

- **Why no Global Average Pooling?** 4 dedicated spatial attention maps lock directly onto Index, Middle, Ring, and Pinky regions so foreground fingers don't wash out occluded far fingers.
- **Why Visual-Direct Residual + Gated `dt-GRU`?** Pure RNN/GRU heads introduce 1–2 frames of causal lag on fast flicks. Adding a direct visual head with a learned temporal gate gives **zero lag** on fast motions while preserving temporal memory through transient occlusions and Wi-Fi frame drops.
- **Why 4-finger focus (no thumb)?** On Quest 3 controllers, the thumb is heavily occluded by the grip and faceplate from an under-mount IR view; keeping a clean 4-finger spatial trunk avoids negative transfer and maximizes Index/Middle/Ring/Pinky precision.

---

## Benchmarks (Official Unseen Holdout `E1` & `E2`)

Trained on **25 takes (66,492 frames)** of dual-view (iPhone + Mac) **WiLoR** 3D ground truth fused with hardware timestamps, evaluated strictly on **2 untouched holdout takes (`E1`, `E2` = 4,956 frames)**.

| Model | Params | `E1` Curl MAE | `E1` Mean `r` | `E1` Overlap MAE | `E2` Curl MAE | `E2` Mean `r` | `E2` Fast MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V5-MNV3` (Default)** | **4.65M** | **4.96°** | **0.9551** | **5.01°** | **4.61°** | **0.9529** | **5.60°** |
| `V5-ConvNeXt-Atto` | 4.97M | 5.75° | 0.9370 | 6.13° | 6.04° | 0.9200 | 7.29° |

![Holdout Benchmark Comparison](assets/showdown_benchmark.png)

### Learned 4-Finger Spatial Attention & Holdout Verification
| 4-Finger Spatial Attention Maps (`E1`) | Clean 4-Finger Holdout Verification (`E1/E2`) |
| :---: | :---: |
| ![4-Finger Spatial Attention](assets/attention_maps.jpg) | ![Clean 4-Finger Verification Strip](assets/clean4_verify_strip.jpg) |

---

## Training & Exporting Your Own Model

Install full training dependencies:
```bash
pip install -r requirements-train.txt
```

Train `Quest3HandV5Net` on prepared `.npz` takes:
```bash
python scripts/train.py \
  --data_dir data/dataset_v5 \
  --out_dir checkpoints_v5 \
  --backbone mobilenetv3_large_100 \
  --epochs 18
```

Export checkpoint to cross-platform **ONNX FP32/FP16** and **Apple CoreML FP16**:
```bash
python scripts/export_models.py \
  --ckpt checkpoints_v5/v5_mnv3.pt \
  --out_dir models \
  --tag v5_mnv3
```
*(Add `--skip_coreml` on Linux/Windows machines.)*

---

## ESP32 Camera Firmware

See [firmware/esp32_quest3_handcam/esp32_quest3_handcam.ino](firmware/esp32_quest3_handcam/esp32_quest3_handcam.ino):
- Supports **Seeed XIAO ESP32-S3 Sense** and **AI Thinker ESP32-CAM**
- Locks manual exposure (`AEC=0`), gain (`AGC=0`), and grayscale mode to eliminate IR brightness pumping when fingers open/close
- Provides both **HTTP MJPEG** (`http://<ESP32_IP>:81/stream`) and low-latency **UDP chunked JPEG** streaming + live HTTP tuning (`/control?aec=260&gain=6&led=64`)

---

## Repository Structure

```text
esp32-ir-finger-tracker/
├── run_live.py                         # Zero-PyTorch live tracker (Right / Left / Dual + UDP)
├── quest3_hand/
│   ├── model.py                        # Quest3HandV5Net + ONNX / CoreML export wrappers
│   ├── filtering.py                    # VelocityAdaptiveSpring critically damped filter
│   ├── kinematics.py                   # Signed sagittal flexion, gimbal-lock-free 3D FK & renderer
│   └── augment.py                      # IR foreground segmentation & GPU domain randomization
├── scripts/
│   ├── train.py                        # V5 multi-objective training pipeline
│   ├── export_models.py                # ONNX FP32/FP16 & Apple CoreML FP16 exporter
│   └── udp_receiver_demo.py            # Minimal UDP JSON client example
├── firmware/
│   └── esp32_quest3_handcam/           # Lock-exposure ESP32-S3 / ESP32-CAM firmware
├── models/
│   ├── quest3_hand_v5_mnv3_fp16.onnx   # Cross-platform FP16 ONNX weights (9.3 MB)
│   └── quest3_hand_v5_mnv3.mlpackage/  # Apple Silicon CoreML FP16 weights (9.2 MB)
└── assets/                             # Preview images & 5s built-in IR demo clip
```

## Acknowledgements

Special thanks to **[@jerryhu07](https://github.com/jerryhu07)** for originating the first-version concept of this project and providing all the recorded multi-view & ESP32 datasets that made training and benchmarking possible.

## License

MIT License — see [LICENSE](LICENSE).
