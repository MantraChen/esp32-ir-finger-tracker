# esp32-ir-finger-tracker

<p align="center">
  <b>English</b> | <a href="README_CN.md">简体中文</a> | <a href="README_JP.md">日本語</a>
</p>

DIY **Valve Index–style 4-finger tracking** (Index / Middle / Ring / Pinky) for VR controllers (**Meta Quest 3**) using a low-cost **ESP32-CAM / ESP32-S3-CAM** monochrome/IR camera.

> **Clone & Run in 60 seconds** — Pre-trained **V6-MNV4-Medium** (`ONNX FP16 17.4 MB` + `Apple CoreML FP16 17.3 MB`) and pure-CPU dual-hand **V6-MNV3-Large** (`ONNX FP16 9.3 MB`) + a 5-second IR sample clip are included. **Zero PyTorch dependency** required for live inference.

![Dual-Hand Live Tracking Preview](assets/dual_live_preview.jpg)

---

## Highlights

- **High Accuracy on Unseen Official Holdout (`E1` & `E2`, 4,956 frames)**:
  - Mean curl MAE **`4.21° – 4.64°`** (`r = 0.959 – 0.960`, Ring `r = 0.9657`, Pinky `r = 0.9628`)
  - Heavy finger overlap / occlusion MAE **`4.68° – 4.84°`**, Splay **`7.31° – 8.81°`**
  - Outputs **4D curl (`curl01` / `curl_deg`)**, **12D decoupled joint angles (`MCP / PIP / DIP`)**, and **3D inter-finger splay (`splay_deg`)**
- **Single-Model Right / Left / Dual-Hand Support**:
  - One shared **8.89M-param** model runs Right hand, Left hand (auto-mirrored IR input + true anatomical Left 3D skeleton, `0.000000°` parity error), or **Dual-Hand live simultaneously** with independent per-hand GRU memory.
- **Zero-Lag, P0-Stabilized & Ultra-Fast (`--backend auto`)**:
  - **Smart Backend Auto-Routing**: automatically picks **Apple CoreML FP16 `V6-MNV4`** (`0.73–0.92 ms`, **1,080–1,370 FPS**) on Apple Silicon, **CUDA/DirectML FP16 `V6-MNV4`** on GPU, and **ONNX FP16 `V6-MNV3`** (`4.97 ms/hand`, **94–100 FPS dual-hand**) on pure-CPU hosts to avoid CPU FP16 tail latency.
  - **Curl-Gated Splay & Calibrated Uncertainty**: C¹ smoothstep splay curl-gating cuts fist gimbal-lock jitter by **37–43%** (with `<0.03°` impact on open-hand splay); temperature-scaled `sigma_deg` (`ECE 1.68° → 0.38°`) and per-finger `confidence` (`[0, 1]`) stream live over UDP JSON.
- **Cross-Person / Cross-Mount Physics Domain Randomization**:
  - Trained with 3D perspective tilt, anisotropic finger width/length scaling, synthetic IR backgrounds, directional motion blur, specular glare, ESP32 low-bitrate artifacts, and Model EMA.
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
| `g` | Toggle high-curl splay gimbal-lock gating |
| `Space` | Reset GRU hidden state |
| `q` / `ESC` | Quit |

> **Mounting tip**: Align each hand's IR preview using `l` / `r` / `t` so the controller handle sits at the **bottom-left** and fingertips extend to the **right** (Index at bottom, Pinky at top).

---

## Architecture (`Quest3HandV5Net`)

```mermaid
flowchart LR
    A["IR Frame (192x256)<br/>+ CoordConv (X, Y)"] --> B["MobileNetV4-Medium / MNV3-Large<br/>Multi-Scale FPN (24x32)"]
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

| Model | Params | `E1` Curl MAE | `E1` Mean `r` | `E1` Overlap | `E2` Curl MAE | `E2` Mean `r` | `E2` Overlap | CoreML (M4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V6-MNV4-Medium` (Default)** | **8.89M** | **4.64°** | **0.9591** | **4.84°** | **4.21°** | **0.9599** | **4.68°** | **0.92 ms (1081 FPS)** |
| `V6-MNV3-Large` (Ultra-Light) | 4.65M | 4.72° | 0.9571 | 4.81° | 4.82° | 0.9513 | 4.72° | 0.64 ms (1558 FPS) |
| `V5-MNV3-Large` (Prev Baseline) | 4.65M | 4.96° | 0.9551 | 5.01° | 4.61° | 0.9529 | 5.40° | 0.56 ms (1780 FPS) |
| `V5-ConvNeXt-Atto` | 4.97M | 5.75° | 0.9370 | 6.13° | 6.04° | 0.9200 | 6.76° | — |

![Holdout Benchmark Comparison](assets/showdown_benchmark.png)

### Learned 4-Finger Spatial Attention & Holdout Verification
| 4-Finger Spatial Attention Maps (`E1`) | Clean 4-Finger Holdout Verification (`E1/E2`) |
| :---: | :---: |
| ![4-Finger Spatial Attention](assets/attention_maps.jpg) | ![Clean 4-Finger Verification Strip](assets/clean4_verify_strip.jpg) |

---

## Training & Exporting Your Own Model

> **Privacy note**: Raw recordings and training datasets are **not** distributed in this repository. Only training code, firmware, runtime, and pre-trained deployment models are included.

Install full training dependencies:
```bash
pip install -r requirements-train.txt
```

Train **V6 (`MobileNetV4-Medium` / `MobileNetV3-Large`)** with full physics domain randomization & optional bidirectional teacher distillation (local GPU or Google Colab A100/H100 — see `training/Quest3_Hand_V6_Colab_A100.ipynb`):
```bash
python training/v6_distill_pipeline.py \
  --data_dir data/dataset_v5 \
  --out_dir checkpoints_v6 \
  --stage students \
  --student_epochs 18
```

Or run the lightweight single-stage local trainer (`scripts/train.py`):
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
  --ckpt checkpoints_v6/student_mnv4_medium.pt \
  --out_dir models \
  --tag v6_mnv4_medium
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
├── run_live.py                         # Zero-PyTorch live tracker (Right / Left / Dual + auto routing + UDP)
├── quest3_hand/
│   ├── model.py                        # Quest3HandV5Net + ONNX / CoreML export wrappers
│   ├── filtering.py                    # P0 splay curl-gating, sigma calibration & VelocityAdaptiveSpring
│   ├── kinematics.py                   # Signed sagittal flexion, gimbal-lock-free 3D FK & renderer
│   └── augment.py                      # IR foreground segmentation & GPU domain randomization
├── training/
│   ├── v6_distill_pipeline.py          # V6 training, physics domain randomization & teacher distillation pipeline
│   ├── Quest3_Hand_V6_Colab_A100.ipynb # Ready-to-run Google Colab A100 training notebook
│   └── V6_H100_Resume.ipynb            # Resumable Colab H100 training notebook
├── scripts/
│   ├── train.py                        # Lightweight local multi-objective training script
│   ├── export_models.py                # ONNX FP32/FP16 & Apple CoreML FP16 exporter
│   ├── verify_p0_runtime.py            # Automated P0 runtime regression test suite
│   └── udp_receiver_demo.py            # Minimal UDP JSON client example
├── firmware/
│   └── esp32_quest3_handcam/           # Lock-exposure ESP32-S3 / ESP32-CAM firmware
├── models/
│   ├── quest3_hand_v6_mnv4_medium_fp16.onnx   # V6 flagship FP16 ONNX weights (17.4 MB)
│   ├── quest3_hand_v6_mnv4_medium.mlpackage/  # V6 flagship Apple CoreML FP16 weights (17.3 MB)
│   ├── quest3_hand_v6_mnv3_large_fp16.onnx    # V6 pure-CPU dual-hand FP16 ONNX weights (9.3 MB)
│   └── quest3_hand_v6_mnv3_large.mlpackage/   # V6 ultra-light Apple CoreML FP16 weights (9.2 MB)
└── assets/                             # Preview images & 5s built-in IR demo clip
```

## Acknowledgements

Special thanks to **[@jerryhu07](https://github.com/jerryhu07)** for originating the first-version concept of this project and providing all the recorded multi-view & ESP32 datasets that made training and benchmarking possible.

## License

MIT License — see [LICENSE](LICENSE).
