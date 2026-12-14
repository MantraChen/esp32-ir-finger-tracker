#pragma once

// ============================================================================
// USER CONFIGURATION — EDIT THESE 3 LINES BEFORE FLASHING!
// ============================================================================
#define WIFI_SSID        "YOUR_WIFI_SSID"
#define WIFI_PASSWORD    "YOUR_WIFI_PASSWORD"
#define PC_TARGET_IP     "192.168.1.100"   // Your PC / Mac IP running run_live.py

// Hand side & UDP port (auto-set by platformio.ini -e left_hand / -e right_hand)
#ifndef Q3HT_HAND_SIDE
#define Q3HT_HAND_SIDE   "right"
#endif

#ifndef Q3HT_UDP_PORT
#define Q3HT_UDP_PORT    9011              // Left=9010, Right=9011
#endif

// Target UVC MJPEG format (USB 2.0 Full-Speed limit is ~4-6 Mbps):
//   - 320x240 @ 30 FPS is the sweet spot for SN9C275 + GC0308 (~180-300 KB/s,
//     leaves >99% Wi-Fi bandwidth free for Virtual Desktop / Air Link VR!).
//   - If your camera fails negotiation on a fixed size, set CAM_WIDTH/CAM_HEIGHT
//     to FRAME_RESOLUTION_ANY and CAM_FPS to 0 to let usb_stream auto-pick!
#define CAM_WIDTH        320
#define CAM_HEIGHT       240
#define CAM_FPS          30

// Waveshare ESP32-S3-Zero onboard WS2812B RGB LED pin
#define STATUS_LED_GPIO  21
#define STATUS_LED_BRIGHTNESS 18           // Low brightness (0..255) so it won't distract in VR

// Optional HTTP MJPEG server port (open http://<ESP_IP>:81/stream in browser to focus lens!)
#define HTTP_STREAM_PORT 81
