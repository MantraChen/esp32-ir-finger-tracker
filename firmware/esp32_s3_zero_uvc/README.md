# Waveshare ESP32-S3-Zero USB-UVC Host Streamer (`SN9C275 / GC0308`)

专为 **微雪 ESP32-S3-Zero (`ESP32-S3FH4R2`: 4MB QIO Flash + 2MB Quad PSRAM)** + **USB 2.0 FS 红外摄像头** 编写的 ESP-IDF 5.x 双核零阻塞推流固件。

## 特性
- **双核解耦零卡顿**：Core 0 专职原生 USB (`GPIO19/20`) UVC 拉流，Core 1 专职 Wi-Fi UDP 分片发送（关闭 Wi-Fi 省电 `WIFI_PS_NONE`），最新帧双缓冲覆盖，杜绝 TCP 队头阻塞与陈旧帧堆积。
- **与 `run_live.py` 字节对齐**：原生发送 `Q3HT` 16 字节头 UDP 分片（左手 `9010`，右手 `9011`），带宽仅约 `180–300 KB/s`，绝不抢占 Virtual Desktop / Air Link 无线串流带宽。
- **自带浏览器调焦预览**：随时访问 `http://<板子IP>:81/stream` 看实时画面调镜头焦距，访问 `/status` 看帧率与内存。
- **板载 `GPIO21` WS2812B 指示灯**（低亮度防干扰）：
  - 🔴 红灯闪：正在连接 Wi-Fi
  - 🟠 橙灯闪：Wi-Fi 已连，等待插上 USB 摄像头
  - 🟢 绿灯常亮：正在向 PC 实时推流
  - 🔵 蓝灯常亮：浏览器正在访问 `/stream` 预览调焦

---

## ⚠️ 烧录前务必注意（防反灌电源！）
根据微雪 `ESP32-S3-Zero` 官方原理图，`5V` 引脚与 Type-C 口 `VBUS` **直连无防倒灌二极管**：
- **插电脑 USB 烧录前，务必先把拨动开关打到 `OFF`（断开 5V 升压板供电）**！
- 因为本固件把原生 USB 口用作 **USB Host** 接摄像头，插电脑刷机时请 **按住板子上的 `BOOT` 键不放 → 轻按一下 `RESET` → 松开 `BOOT`** 进入 ROM 下载模式。

---

## 一键编译与烧录（PlatformIO）

1. 修改 [src/user_config.h](src/user_config.h) 里的 `WIFI_SSID`、`WIFI_PASSWORD` 和电脑局域网 IP `PC_TARGET_IP`。
2. 分别烧录左右手（自动区分端口 `9010` / `9011`）：
   ```bash
   cd esp32-ir-finger-tracker/firmware/esp32_s3_zero_uvc

   # 烧录左手板（推流到 PC UDP 9010）
   pio run -e left_hand -t upload

   # 烧录右手板（推流到 PC UDP 9011）
   pio run -e right_hand -t upload
   ```
3. 拔掉电脑线 → 通过 Mini OTG 插上摄像头 → 拨动开关打到 `ON` 上电 → 等绿灯亮起，在 PC 上启动：
   ```bash
   # 终端 1：V6 VR 模式推理（无窗口、限 45 FPS、2 线程防抢 VRChat 资源）
   python run_live.py --dual --vr_mode --left_source udp://:9010 --right_source udp://:9011

   # 终端 2：VRChat OSC 桥接（同时可选 --mirror_udp 给 Three.js 控制台）
   python scripts/vrc_bridge.py --listen 127.0.0.1:9001 --vrchat_osc 127.0.0.1:9000
   ```
