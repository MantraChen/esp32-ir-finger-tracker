/*
 * Quest 3 + Waveshare ESP32-S3-Zero USB-UVC Host Hand-Tracking Streamer
 * =====================================================================
 * Hardware:
 *   - Waveshare ESP32-S3-Zero (ESP32-S3FH4R2: 4MB Flash + 2MB Quad PSRAM)
 *   - Yayisheng 120FPS Monochrome IR USB 2.0 FS Camera (SN9C275 + GC0308) via Mini OTG
 *   - Native USB Host on GPIO19 (D-) / GPIO20 (D+)
 *   - Onboard WS2812B Status LED on GPIO21
 *
 * Architecture (zero USB drops, zero TCP head-of-line stall):
 *   - Core 0: espressif/usb_stream UVC Host receives MJPEG frames -> copies latest frame
 *             into PSRAM double-buffer and notifies Wi-Fi TX task (non-blocking!).
 *   - Core 1: Dedicated UDP TX task fragments JPEG into MTU-safe 1400B Q3HT packets
 *             matching `quest3_hand/udp_stream.py` (`udp://:9010` left / `udp://:9011` right).
 *   - Optional HTTP MJPEG server on port 81 (`http://<ip>:81/stream`) + `/status` JSON
 *     for one-click lens focus checking in any browser.
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"

#include "esp_err.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs_flash.h"

#include "led_strip.h"
#include "usb_stream.h"
#include "user_config.h"

static const char *TAG = "Q3HT_UVC";

// ============================================================================
// Wire Protocol Constants (100% byte-identical to quest3_hand/udp_stream.py)
// ============================================================================
#define Q3HT_HEADER_SIZE   16
#define Q3HT_MAX_PAYLOAD   1400
#define UVC_XFER_BUF_SIZE  (48 * 1024)
#define UVC_FRAME_BUF_SIZE (64 * 1024)

typedef struct __attribute__((packed)) {
    char     magic[4];    // "Q3HT"
    uint32_t frame_id;
    uint32_t esp_us;
    uint16_t chunk_idx;
    uint16_t num_chunks;
} q3ht_hdr_t;

_Static_assert(sizeof(q3ht_hdr_t) == Q3HT_HEADER_SIZE, "Q3HT header must be 16 bytes");

// ============================================================================
// Shared Runtime State (Latest-Frame PSRAM Buffers + Stats)
// ============================================================================
static EventGroupHandle_t s_wifi_evt;
#define WIFI_CONNECTED_BIT BIT0

static led_strip_handle_t s_led = NULL;
static volatile bool s_wifi_ok = false;
static volatile bool s_cam_ok = false;
static volatile bool s_http_active = false;

static SemaphoreHandle_t s_buf_mux = NULL;
static uint8_t *s_latest_jpg = NULL;
static size_t   s_latest_len = 0;
static uint32_t s_latest_fid = 0;
static uint32_t s_latest_ts  = 0;

static uint8_t *s_udp_copy_buf = NULL;
static uint8_t *s_http_copy_buf = NULL;
static TaskHandle_t s_udp_task_handle = NULL;

static volatile uint32_t s_frames_rx = 0;
static volatile uint32_t s_frames_tx = 0;
static volatile uint32_t s_frames_overwritten = 0;
static char s_ip_str[20] = "0.0.0.0";

// ============================================================================
// Status WS2812B LED (GPIO21)
// ============================================================================
static void status_led_init(void)
{
    led_strip_config_t strip_cfg = {
        .strip_gpio_num = STATUS_LED_GPIO,
        .max_leds = 1,
        .led_pixel_format = LED_PIXEL_FORMAT_GRB,
        .led_model = LED_MODEL_WS2812,
        .flags.invert_out = false,
    };
    led_strip_rmt_config_t rmt_cfg = {
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = 10 * 1000 * 1000,
        .flags.with_dma = false,
    };
    if (led_strip_new_rmt_device(&strip_cfg, &rmt_cfg, &s_led) == ESP_OK) {
        led_strip_clear(s_led);
    }
}

static void status_led_set(uint8_t r, uint8_t g, uint8_t b)
{
    if (!s_led) return;
    led_strip_set_pixel(s_led, 0, r, g, b);
    led_strip_refresh(s_led);
}

static void status_led_task(void *arg)
{
    (void)arg;
    const uint8_t br = STATUS_LED_BRIGHTNESS;
    bool phase = false;
    uint32_t last_tx = 0;

    while (1) {
        phase = !phase;
        uint32_t cur_tx = s_frames_tx;
        bool streaming = (cur_tx != last_tx);
        last_tx = cur_tx;

        if (!s_wifi_ok) {
            // Red blink: connecting to Wi-Fi
            status_led_set(phase ? br : 0, 0, 0);
        } else if (!s_cam_ok) {
            // Amber blink: Wi-Fi OK, waiting for USB UVC camera
            status_led_set(phase ? br : 2, phase ? (br / 2) : 1, 0);
        } else if (s_http_active) {
            // Cyan-Blue: browser HTTP MJPEG focus preview active
            status_led_set(0, br / 3, br);
        } else if (streaming) {
            // Solid dim Green: streaming live UDP frames to PC
            status_led_set(0, br, 0);
        } else {
            // Dim Green blink: camera ready, idle
            status_led_set(0, phase ? br : 2, 0);
        }
        vTaskDelay(pdMS_TO_TICKS(500));
    }
}

// ============================================================================
// Wi-Fi STA (Low-Latency Mode: Power Save OFF)
// ============================================================================
static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        s_wifi_ok = false;
        xEventGroupClearBits(s_wifi_evt, WIFI_CONNECTED_BIT);
        ESP_LOGW(TAG, "Wi-Fi disconnected, reconnecting...");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)data;
        snprintf(s_ip_str, sizeof(s_ip_str), IPSTR, IP2STR(&ev->ip_info.ip));
        ESP_LOGI(TAG, "Wi-Fi connected! IP=%s | Hand=%s | UDP->%s:%d | HTTP=http://%s:%d/stream",
                 s_ip_str, Q3HT_HAND_SIDE, PC_TARGET_IP, Q3HT_UDP_PORT, s_ip_str, HTTP_STREAM_PORT);
        s_wifi_ok = true;
        xEventGroupSetBits(s_wifi_evt, WIFI_CONNECTED_BIT);
    }
}

static void wifi_init_sta(void)
{
    s_wifi_evt = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    wifi_config_t wcfg = {0};
    strncpy((char *)wcfg.sta.ssid, WIFI_SSID, sizeof(wcfg.sta.ssid) - 1);
    strncpy((char *)wcfg.sta.password, WIFI_PASSWORD, sizeof(wcfg.sta.password) - 1);
    wcfg.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wcfg));
    ESP_ERROR_CHECK(esp_wifi_start());
    // CRITICAL: disable Wi-Fi modem sleep so UDP frames never suffer 100ms beacon jitter!
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
}

// ============================================================================
// Core 1: Ultra-Low-Latency Q3HT UDP Chunked-JPEG TX Task
// ============================================================================
static void udp_tx_task(void *arg)
{
    (void)arg;
    uint8_t pkt_buf[Q3HT_HEADER_SIZE + Q3HT_MAX_PAYLOAD];
    int sock = -1;
    struct sockaddr_in dest = {0};
    dest.sin_family = AF_INET;
    dest.sin_port = htons(Q3HT_UDP_PORT);
    inet_pton(AF_INET, PC_TARGET_IP, &dest.sin_addr);

    uint32_t last_sent_fid = 0;

    while (1) {
        // Wait for next fresh frame notification (0% CPU while idle)
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(200));
        if (!s_wifi_ok) {
            continue;
        }
        if (sock < 0) {
            sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
            if (sock < 0) {
                vTaskDelay(pdMS_TO_TICKS(500));
                continue;
            }
        }

        size_t len = 0;
        uint32_t fid = 0, ts_us = 0;
        if (xSemaphoreTake(s_buf_mux, pdMS_TO_TICKS(5)) == pdTRUE) {
            if (s_latest_len > 0 && s_latest_fid != last_sent_fid) {
                len = s_latest_len;
                fid = s_latest_fid;
                ts_us = s_latest_ts;
                memcpy(s_udp_copy_buf, s_latest_jpg, len);
            }
            xSemaphoreGive(s_buf_mux);
        }
        if (len == 0) {
            continue;
        }

        uint16_t num_chunks = (uint16_t)((len + Q3HT_MAX_PAYLOAD - 1) / Q3HT_MAX_PAYLOAD);
        q3ht_hdr_t hdr = {
            .magic = {'Q', '3', 'H', 'T'},
            .frame_id = fid,
            .esp_us = ts_us,
            .chunk_idx = 0,
            .num_chunks = num_chunks,
        };

        for (uint16_t c = 0; c < num_chunks; ++c) {
            size_t off = (size_t)c * Q3HT_MAX_PAYLOAD;
            size_t chunk_len = (len - off > Q3HT_MAX_PAYLOAD) ? Q3HT_MAX_PAYLOAD : (len - off);
            hdr.chunk_idx = c;
            memcpy(pkt_buf, &hdr, Q3HT_HEADER_SIZE);
            memcpy(pkt_buf + Q3HT_HEADER_SIZE, s_udp_copy_buf + off, chunk_len);
            sendto(sock, pkt_buf, Q3HT_HEADER_SIZE + chunk_len, 0, (struct sockaddr *)&dest, sizeof(dest));
        }
        last_sent_fid = fid;
        s_frames_tx++;
    }
}

// ============================================================================
// Optional HTTP MJPEG Focus-Check Stream (http://<ip>:81/stream) & /status
// ============================================================================
#define PART_BOUNDARY "q3htframe"
static const char *STREAM_CTYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *STREAM_BOUND = "\r\n--" PART_BOUNDARY "\r\n";
static const char *STREAM_PART  = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t http_stream_handler(httpd_req_t *req)
{
    esp_err_t res = httpd_resp_set_type(req, STREAM_CTYPE);
    if (res != ESP_OK) return res;
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    s_http_active = true;
    uint32_t last_fid = 0;
    char hdr_buf[96];

    while (1) {
        size_t len = 0;
        uint32_t fid = 0;
        if (xSemaphoreTake(s_buf_mux, pdMS_TO_TICKS(10)) == pdTRUE) {
            if (s_latest_len > 0 && s_latest_fid != last_fid) {
                len = s_latest_len;
                fid = s_latest_fid;
                memcpy(s_http_copy_buf, s_latest_jpg, len);
            }
            xSemaphoreGive(s_buf_mux);
        }
        if (len == 0) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        last_fid = fid;
        int hlen = snprintf(hdr_buf, sizeof(hdr_buf), STREAM_PART, (unsigned)len);
        if (httpd_resp_send_chunk(req, STREAM_BOUND, strlen(STREAM_BOUND)) != ESP_OK ||
            httpd_resp_send_chunk(req, hdr_buf, hlen) != ESP_OK ||
            httpd_resp_send_chunk(req, (const char *)s_http_copy_buf, len) != ESP_OK) {
            break;
        }
    }
    s_http_active = false;
    return ESP_OK;
}

static esp_err_t http_status_handler(httpd_req_t *req)
{
    char buf[256];
    int n = snprintf(
        buf, sizeof(buf),
        "{\"hand\":\"%s\",\"ip\":\"%s\",\"udp_target\":\"%s:%d\",\"cam_ok\":%s,"
        "\"rx_frames\":%lu,\"tx_frames\":%lu,\"overwritten\":%lu,\"free_heap\":%lu}\n",
        Q3HT_HAND_SIDE, s_ip_str, PC_TARGET_IP, Q3HT_UDP_PORT,
        s_cam_ok ? "true" : "false",
        (unsigned long)s_frames_rx, (unsigned long)s_frames_tx,
        (unsigned long)s_frames_overwritten, (unsigned long)esp_get_free_heap_size()
    );
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_send(req, buf, n);
}

static void start_http_server(void)
{
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.server_port = HTTP_STREAM_PORT;
    cfg.ctrl_port = 32769;
    cfg.core_id = 1;
    httpd_handle_t server = NULL;
    if (httpd_start(&server, &cfg) == ESP_OK) {
        httpd_uri_t stream_uri = {.uri = "/stream", .method = HTTP_GET, .handler = http_stream_handler};
        httpd_uri_t status_uri = {.uri = "/status", .method = HTTP_GET, .handler = http_status_handler};
        httpd_register_uri_handler(server, &stream_uri);
        httpd_register_uri_handler(server, &status_uri);
        ESP_LOGI(TAG, "HTTP focus-preview server started on port %d (/stream, /status)", HTTP_STREAM_PORT);
    }
}

// ============================================================================
// Core 0: USB-UVC Host Callback (Non-Blocking Copy into Latest-Frame Buffer!)
// ============================================================================
static void camera_frame_cb(uvc_frame_t *frame, void *ptr)
{
    (void)ptr;
    if (!frame || !frame->data || frame->data_bytes < 128 || frame->data_bytes > UVC_FRAME_BUF_SIZE) {
        return;
    }
    // Verify JPEG SOI marker (0xFF 0xD8) to drop corrupted USB transfers cleanly
    const uint8_t *d = (const uint8_t *)frame->data;
    if (d[0] != 0xFF || d[1] != 0xD8) {
        return;
    }

    uint32_t ts_us = (uint32_t)(esp_timer_get_time() & 0xFFFFFFFFULL);
    if (xSemaphoreTake(s_buf_mux, 0) == pdTRUE) {
        if (s_latest_len > 0 && s_latest_fid != s_frames_tx) {
            s_frames_overwritten++;
        }
        memcpy(s_latest_jpg, d, frame->data_bytes);
        s_latest_len = frame->data_bytes;
        s_latest_fid = ++s_frames_rx;
        s_latest_ts = ts_us;
        xSemaphoreGive(s_buf_mux);
        if (s_udp_task_handle) {
            xTaskNotifyGive(s_udp_task_handle);
        }
    }
}

static void stream_state_cb(usb_stream_state_t event, void *arg)
{
    (void)arg;
    if (event == STREAM_CONNECTED) {
        s_cam_ok = true;
        size_t fsize = 0, cur_idx = 0;
        uvc_frame_size_list_get(NULL, &fsize, &cur_idx);
        if (fsize > 0) {
            uvc_frame_size_t *list = malloc(fsize * sizeof(uvc_frame_size_t));
            if (list) {
                uvc_frame_size_list_get(list, NULL, NULL);
                ESP_LOGI(TAG, "USB Camera CONNECTED! Supported MJPEG modes (%u):", (unsigned)fsize);
                for (size_t i = 0; i < fsize; ++i) {
                    ESP_LOGI(TAG, "  [%u]%s %ux%u @ %.1f FPS",
                             (unsigned)i, (i == cur_idx ? "*" : " "),
                             list[i].width, list[i].height,
                             list[i].interval ? (1e7 / (double)list[i].interval) : 0.0);
                }
                free(list);
            }
        }
    } else if (event == STREAM_DISCONNECTED) {
        s_cam_ok = false;
        ESP_LOGW(TAG, "USB Camera DISCONNECTED — waiting for reconnection...");
    }
}

// ============================================================================
// Entry Point
// ============================================================================
void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }

    ESP_LOGI(TAG, "=== Quest 3 ESP32-S3-Zero USB-UVC Streamer [%s -> %s:%d] ===",
             Q3HT_HAND_SIDE, PC_TARGET_IP, Q3HT_UDP_PORT);

    status_led_init();
    s_buf_mux = xSemaphoreCreateMutex();
    s_latest_jpg    = heap_caps_malloc(UVC_FRAME_BUF_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_udp_copy_buf  = heap_caps_malloc(UVC_FRAME_BUF_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_http_copy_buf = heap_caps_malloc(UVC_FRAME_BUF_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    uint8_t *xfer_a = heap_caps_malloc(UVC_XFER_BUF_SIZE,  MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    uint8_t *xfer_b = heap_caps_malloc(UVC_XFER_BUF_SIZE,  MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    uint8_t *fbuf   = heap_caps_malloc(UVC_FRAME_BUF_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    assert(s_latest_jpg && s_udp_copy_buf && s_http_copy_buf && xfer_a && xfer_b && fbuf);

    wifi_init_sta();
    xTaskCreatePinnedToCore(status_led_task, "q3ht_led", 3072, NULL, 2, NULL, 1);
    xTaskCreatePinnedToCore(udp_tx_task,     "q3ht_udp", 6144, NULL, 6, &s_udp_task_handle, 1);
    start_http_server();

    uvc_config_t uvc_cfg = {
        .frame_width       = CAM_WIDTH,
        .frame_height      = CAM_HEIGHT,
        .frame_interval    = (CAM_FPS > 0) ? FPS2INTERVAL(CAM_FPS) : 0,
        .xfer_buffer_size  = UVC_XFER_BUF_SIZE,
        .xfer_buffer_a     = xfer_a,
        .xfer_buffer_b     = xfer_b,
        .frame_buffer_size = UVC_FRAME_BUF_SIZE,
        .frame_buffer      = fbuf,
        .frame_cb          = &camera_frame_cb,
        .frame_cb_arg      = NULL,
    };

    ESP_ERROR_CHECK(uvc_streaming_config(&uvc_cfg));
    ESP_ERROR_CHECK(usb_streaming_state_register(&stream_state_cb, NULL));
    ESP_ERROR_CHECK(usb_streaming_start());
    ESP_LOGI(TAG, "USB-UVC Host active on GPIO19/20. Plug in SN9C275/GC0308 via Mini OTG!");

    uint32_t prev_rx = 0, prev_tx = 0;
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));
        uint32_t rx = s_frames_rx, tx = s_frames_tx;
        ESP_LOGI(TAG, "[%s] WiFi=%d Cam=%d | RX=%.1f FPS | UDP_TX=%.1f FPS | overwritten=%lu | heap=%lu",
                 Q3HT_HAND_SIDE, s_wifi_ok, s_cam_ok,
                 (rx - prev_rx) / 5.0f, (tx - prev_tx) / 5.0f,
                 (unsigned long)s_frames_overwritten, (unsigned long)esp_get_free_heap_size());
        prev_rx = rx;
        prev_tx = tx;
    }
}
