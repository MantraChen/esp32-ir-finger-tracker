/*
 * Quest 3 + ESP32-CAM / ESP32-S3-CAM High-FPS IR Hand Tracking Firmware
 *
 * Optimizations specifically for Quest 3 Valve-Index-style Finger Tracking:
 *   1. Fast QVGA (320x240) grayscale/JPEG capture (~45-60 FPS on ESP32-S3 / ~30-45 FPS on ESP32)
 *   2. Disables AWB / AEC / AGC and locks manual exposure & gain so IR brightness NEVER pumps
 *      when fingers open or close!
 *   3. Dual streaming:
 *        - Ultra-low-latency UDP chunked JPEG stream (port 9010) with embedded microsecond
 *          esp_timer_get_time() + frame_id header (zero TCP head-of-line stall!)
 *        - Standard HTTP MJPEG stream at http://<IP>:81/stream (direct OpenCV compatibility)
 *        - Runtime IR exposure/gain/LED tuning via HTTP GET:
 *            http://<IP>/control?aec=280&gain=4&led=80
 *
 * Board: ESP32-S3 Dev Module (PSRAM OPI) or AI Thinker ESP32-CAM
 * Select your camera pinout below (#define CAMERA_MODEL_...) before flashing.
 */

#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include <WiFi.h>
#include <WiFiUdp.h>

// ==================== USER CONFIGURATION ====================
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// Optional low-latency UDP receiver (your PC/Mac IP running realtime_infer.py / vr_bridge.py)
const char* UDP_HOST_IP   = "192.168.1.100";
const uint16_t UDP_PORT   = 9010;
const bool ENABLE_UDP     = true;

// Camera pinout selection (uncomment ONE):
#define CAMERA_MODEL_XIAO_ESP32S3
// #define CAMERA_MODEL_AI_THINKER

// Optional IR LED PWM pin (-1 to disable)
#define IR_LED_PIN        -1
#define IR_LED_DEFAULT_PWM 64   // 0..255 (keep low so it doesn't interfere with Quest 3 tracking LEDs!)

// Fixed manual IR camera parameters (prevents exposure pumping!)
static int g_manual_aec  = 260; // 0..1200 (lower = less motion blur!)
static int g_manual_gain = 6;   // 0..30
static int g_jpeg_qual   = 14;  // 10..25 (higher number = smaller packet = higher FPS)
// ============================================================

#if defined(CAMERA_MODEL_XIAO_ESP32S3)
  #define PWDN_GPIO_NUM     -1
  #define RESET_GPIO_NUM    -1
  #define XCLK_GPIO_NUM     10
  #define SIOD_GPIO_NUM     40
  #define SIOC_GPIO_NUM     39
  #define Y9_GPIO_NUM       48
  #define Y8_GPIO_NUM       11
  #define Y7_GPIO_NUM       12
  #define Y6_GPIO_NUM       14
  #define Y5_GPIO_NUM       16
  #define Y4_GPIO_NUM       18
  #define Y3_GPIO_NUM       17
  #define Y2_GPIO_NUM       15
  #define VSYNC_GPIO_NUM    38
  #define HREF_GPIO_NUM     47
  #define PCLK_GPIO_NUM     13
#elif defined(CAMERA_MODEL_AI_THINKER)
  #define PWDN_GPIO_NUM     32
  #define RESET_GPIO_NUM    -1
  #define XCLK_GPIO_NUM     0
  #define SIOD_GPIO_NUM     26
  #define SIOC_GPIO_NUM     27
  #define Y9_GPIO_NUM       35
  #define Y8_GPIO_NUM       34
  #define Y7_GPIO_NUM       39
  #define Y6_GPIO_NUM       36
  #define Y5_GPIO_NUM       21
  #define Y4_GPIO_NUM       19
  #define Y3_GPIO_NUM       18
  #define Y2_GPIO_NUM       5
  #define VSYNC_GPIO_NUM    25
  #define HREF_GPIO_NUM     23
  #define PCLK_GPIO_NUM     22
#endif

static WiFiUDP udp;
static httpd_handle_t stream_httpd = NULL;
static httpd_handle_t ctrl_httpd   = NULL;
static uint32_t g_frame_seq = 0;

// Apply fixed manual IR sensor settings (no auto-exposure pumping!)
static void apply_ir_sensor_settings() {
  sensor_t* s = esp_camera_sensor_get();
  if (!s) return;
  s->set_special_effect(s, 2);     // 2 = Grayscale (faster JPEG & matches training domain)
  s->set_whitebal(s, 0);           // Disable AWB
  s->set_awb_gain(s, 0);
  s->set_exposure_ctrl(s, 0);      // Disable AEC (prevent brightness pumping!)
  s->set_aec2(s, 0);
  s->set_aec_value(s, g_manual_aec);
  s->set_gain_ctrl(s, 0);          // Disable AGC
  s->set_agc_gain(s, g_manual_gain);
  s->set_bpc(s, 1);                // Bad pixel correction
  s->set_wpc(s, 1);
  s->set_lenc(s, 1);               // Lens shading correction
  s->set_quality(s, g_jpeg_qual);
}

// Low-latency UDP chunked JPEG sender with 16-byte header:
// [magic=0x51334854 "Q3HT" (4B)] [frame_id (4B)] [esp_us (4B)] [chunk_idx (2B)] [num_chunks (2B)]
static void send_frame_udp(const uint8_t* buf, size_t len, uint32_t frame_id, uint32_t ts_us) {
  const size_t MAX_PAYLOAD = 1400;
  uint16_t num_chunks = (uint16_t)((len + MAX_PAYLOAD - 1) / MAX_PAYLOAD);
  uint8_t header[16];
  header[0] = 'Q'; header[1] = '3'; header[2] = 'H'; header[3] = 'T';
  memcpy(header + 4, &frame_id, 4);
  memcpy(header + 8, &ts_us, 4);
  memcpy(header + 14, &num_chunks, 2);

  for (uint16_t c = 0; c < num_chunks; ++c) {
    memcpy(header + 12, &c, 2);
    size_t offset = (size_t)c * MAX_PAYLOAD;
    size_t chunk_len = (offset + MAX_PAYLOAD <= len) ? MAX_PAYLOAD : (len - offset);
    udp.beginPacket(UDP_HOST_IP, UDP_PORT);
    udp.write(header, 16);
    udp.write(buf + offset, chunk_len);
    udp.endPacket();
  }
}

// HTTP MJPEG stream handler (:81/stream)
#define PART_BOUNDARY "123456789000000000000987654321"
static const char* STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char* STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\nX-Timestamp-Us: %u\r\n\r\n";

static esp_err_t stream_handler(httpd_req_t* req) {
  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  char part_buf[128];
  while (true) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
      delay(2);
      continue;
    }
    uint32_t ts_us = (uint32_t)(esp_timer_get_time() & 0xFFFFFFFF);
    uint32_t seq = ++g_frame_seq;

    if (ENABLE_UDP) {
      send_frame_udp(fb->buf, fb->len, seq, ts_us);
    }

    size_t hlen = snprintf(part_buf, sizeof(part_buf), STREAM_PART, (unsigned)fb->len, (unsigned)ts_us);
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, part_buf, hlen);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (res != ESP_OK) break;
  }
  return res;
}

// Runtime control handler: /control?aec=260&gain=6&qual=14&led=64
static esp_err_t control_handler(httpd_req_t* req) {
  char query[128] = {0};
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    char val[16];
    if (httpd_query_key_value(query, "aec", val, sizeof(val)) == ESP_OK)  g_manual_aec  = atoi(val);
    if (httpd_query_key_value(query, "gain", val, sizeof(val)) == ESP_OK) g_manual_gain = atoi(val);
    if (httpd_query_key_value(query, "qual", val, sizeof(val)) == ESP_OK) g_jpeg_qual   = atoi(val);
    if (httpd_query_key_value(query, "led", val, sizeof(val)) == ESP_OK && IR_LED_PIN >= 0) {
      analogWrite(IR_LED_PIN, constrain(atoi(val), 0, 255));
    }
    apply_ir_sensor_settings();
  }
  char resp[128];
  snprintf(resp, sizeof(resp), "{\"aec\":%d,\"gain\":%d,\"qual\":%d}", g_manual_aec, g_manual_gain, g_jpeg_qual);
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, resp, strlen(resp));
}

static void start_servers() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = 80;
  if (httpd_start(&ctrl_httpd, &cfg) == ESP_OK) {
    httpd_uri_t ctrl_uri = { .uri = "/control", .method = HTTP_GET, .handler = control_handler, .user_ctx = NULL };
    httpd_register_uri_handler(ctrl_httpd, &ctrl_uri);
  }

  httpd_config_t scfg = HTTPD_DEFAULT_CONFIG();
  scfg.server_port = 81;
  scfg.ctrl_port += 1;
  if (httpd_start(&stream_httpd, &scfg) == ESP_OK) {
    httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };
    httpd_register_uri_handler(stream_httpd, &stream_uri);
  }
}

void setup() {
  Serial.begin(115200);
  if (IR_LED_PIN >= 0) {
    pinMode(IR_LED_PIN, OUTPUT);
    analogWrite(IR_LED_PIN, IR_LED_DEFAULT_PWM);
  }

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_QVGA;   // 320x240 -> 45-60 FPS, plenty for 192x144 model input
  config.jpeg_quality = g_jpeg_qual;
  config.fb_count     = 2;
  config.grab_mode    = CAMERA_GRAB_LATEST; // Always drop stale frames -> minimum VR latency!

  if (esp_camera_init(&config) != ESP_OK) {
    Serial.println("ERROR: esp_camera_init failed!");
    return;
  }
  apply_ir_sensor_settings();

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false); // CRITICAL: disable WiFi power-save to eliminate 50-150ms latency spikes!
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print(".");
  }
  Serial.printf("\nQuest3 HandCam ready! MJPEG: http://%s:81/stream | UDP -> %s:%u\n",
                WiFi.localIP().toString().c_str(), UDP_HOST_IP, UDP_PORT);
  start_servers();
}

void loop() {
  // Standalone UDP push when no HTTP client is connected
  if (ENABLE_UDP) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) {
      uint32_t ts_us = (uint32_t)(esp_timer_get_time() & 0xFFFFFFFF);
      send_frame_udp(fb->buf, fb->len, ++g_frame_seq, ts_us);
      esp_camera_fb_return(fb);
    }
  } else {
    delay(100);
  }
}
