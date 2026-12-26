/*  Smart Dustbin AI — Recyclable vs Non-Recyclable
 *  AI-Thinker ESP32-CAM + GC2145 (no HW JPEG). Production build.
 *  /c is on-demand JPEG capture. /s is a 20-byte JSON polled at 500 ms. */

#include <WiFi.h>
#include <WebServer.h>
#include <final_project_inferencing.h>
#include "esp_camera.h"
#include "img_converters.h"
#include "esp_heap_caps.h"

static const char *SSID = "Pushkar", *PASS = "987654321";
static WebServer srv(80);

// Packed atomic telemetry: bits 0..7=state, 8..15=confidence%, 16..31=inf_ms
static volatile uint32_t telem_word = 0;
static volatile bool wifi_up = false;
static SemaphoreHandle_t cam_mtx = nullptr;

#define W 320
#define H 240
#define EI_W EI_CLASSIFIER_INPUT_WIDTH
#define EI_H EI_CLASSIFIER_INPUT_HEIGHT

static camera_config_t cam_cfg = {
    .pin_pwdn = 32, .pin_reset = -1, .pin_xclk = 0,
    .pin_sscb_sda = 26, .pin_sscb_scl = 27,
    .pin_d7 = 35, .pin_d6 = 34, .pin_d5 = 39, .pin_d4 = 36,
    .pin_d3 = 21, .pin_d2 = 19, .pin_d1 = 18, .pin_d0 = 5,
    .pin_vsync = 25, .pin_href = 23, .pin_pclk = 22,
    .xclk_freq_hz = 20000000,
    .ledc_timer = LEDC_TIMER_0, .ledc_channel = LEDC_CHANNEL_0,
    .pixel_format = PIXFORMAT_RGB565,
    .frame_size   = FRAMESIZE_QVGA,
    .jpeg_quality = 12,
    .fb_count     = 2,
    .fb_location  = CAMERA_FB_IN_PSRAM,
    .grab_mode    = CAMERA_GRAB_LATEST,
};

static bool          ready = false;
static TfLiteTensor *ei_in = nullptr; // persistent 96x96x3 INT8 tensor in arena

// Precomputed X resize lookup & 2-row DRAM decode cache for fused RGB565->96x96
struct ResizeXLut {
    uint16_t tx0;
    uint16_t tx1;
    uint16_t nx_frac;
    uint16_t x_frac;
};
static ResizeXLut x_lut[EI_W];
static uint8_t row_cache[2][W * 3] __attribute__((aligned(4)));
static int crop_w = 0, crop_h = 0, start_x = 0, start_y = 0;
static uint32_t src_y_frac = 0;

static void init_resize_lut() {
    if (W > H) {
        crop_w = (uint32_t)(EI_W * H) / EI_H;
        crop_h = H;
    } else {
        crop_h = (uint32_t)(EI_H * W) / EI_W;
        crop_w = W;
    }
    start_x = (W - crop_w) / 2;
    start_y = (H - crop_h) / 2;

    const uint32_t src_x_frac = ((uint32_t)crop_w << 14) / EI_W;
    src_y_frac = ((uint32_t)crop_h << 14) / EI_H;

    uint32_t acc = 0;
    for (int x = 0; x < EI_W; x++) {
        int sx = (int)(acc >> 14);
        int sx1 = (sx + 1 < crop_w) ? (sx + 1) : sx;
        uint16_t xf = (uint16_t)(acc & 0x3FFF);
        x_lut[x].tx0 = (uint16_t)(sx * 3);
        x_lut[x].tx1 = (uint16_t)(sx1 * 3);
        x_lut[x].x_frac = xf;
        x_lut[x].nx_frac = (uint16_t)(16384 - xf);
        acc += src_x_frac;
    }
}

// Decode a single cropped scanline from PSRAM RGB565 (big-endian) into internal DRAM RGB888
static inline void decode_rgb565_crop_row(const uint8_t *fb_buf, int src_y, uint8_t *dst) {
    const uint8_t *src = fb_buf + ((size_t)src_y * W + start_x) * 2;
    int i = 0;
    if (((uintptr_t)src & 3) == 0) {
        for (; i + 1 < crop_w; i += 2, src += 4, dst += 6) {
            uint32_t w;
            memcpy(&w, src, 4);
            const uint8_t b0 = (uint8_t)w, b1 = (uint8_t)(w >> 8);
            const uint8_t b2 = (uint8_t)(w >> 16), b3 = (uint8_t)(w >> 24);
            dst[0] = (uint8_t)(b0 & 0xF8);
            dst[1] = (uint8_t)((b0 << 5) | ((b1 >> 3) & 0x1C));
            dst[2] = (uint8_t)(b1 << 3);
            dst[3] = (uint8_t)(b2 & 0xF8);
            dst[4] = (uint8_t)((b2 << 5) | ((b3 >> 3) & 0x1C));
            dst[5] = (uint8_t)(b3 << 3);
        }
    }
    for (; i < crop_w; i++, src += 2, dst += 3) {
        const uint8_t b0 = src[0];
        const uint8_t b1 = src[1];
        dst[0] = (uint8_t)(b0 & 0xF8);
        dst[1] = (uint8_t)((b0 << 5) | ((b1 >> 3) & 0x1C));
        dst[2] = (uint8_t)(b1 << 3);
    }
}

static int8_t out_row[EI_W * 3] __attribute__((aligned(4)));

// Single-pass center-crop + bilinear downsample + zero-point shift (-128) directly to INT8 tensor
static void rgb565_crop_resize_i8(const uint8_t *fb_buf, int8_t *dst) {
    int cached_y[2] = { -1, -1 };
    uint32_t y_acc = 0;

    for (int y = 0; y < EI_H; y++) {
        const int ty = (int)(y_acc >> 14);
        const int ty1 = (ty + 1 < crop_h) ? (ty + 1) : ty;
        const uint32_t yf = y_acc & 0x3FFF;
        const uint32_t nyf = 16384u - yf;
        y_acc += src_y_frac;

        const int sy0 = start_y + ty;
        const int sy1 = start_y + ty1;

        int slot0 = -1, slot1 = -1;
        if (cached_y[0] == sy0) slot0 = 0;
        else if (cached_y[1] == sy0) slot0 = 1;
        if (cached_y[0] == sy1) slot1 = 0;
        else if (cached_y[1] == sy1) slot1 = 1;

        if (slot0 < 0) {
            slot0 = (slot1 == 0) ? 1 : 0;
            cached_y[slot0] = sy0;
            decode_rgb565_crop_row(fb_buf, sy0, row_cache[slot0]);
        }
        if (slot1 < 0) {
            if (sy1 == sy0) {
                slot1 = slot0;
            } else {
                slot1 = (slot0 == 0) ? 1 : 0;
                cached_y[slot1] = sy1;
                decode_rgb565_crop_row(fb_buf, sy1, row_cache[slot1]);
            }
        }

        const uint8_t *r0 = row_cache[slot0];
        const uint8_t *r1 = row_cache[slot1];
        int8_t *op = out_row;

        for (int x = 0; x < EI_W; x++, op += 3) {
            const ResizeXLut *xl = &x_lut[x];
            const uint32_t tx0 = xl->tx0;
            const uint32_t tx1 = xl->tx1;
            const uint32_t xf  = xl->x_frac;
            const uint32_t nxf = xl->nx_frac;

            const uint32_t top0 = (r0[tx0 + 0] * nxf + r0[tx1 + 0] * xf + 8192u) >> 14;
            const uint32_t bot0 = (r1[tx0 + 0] * nxf + r1[tx1 + 0] * xf + 8192u) >> 14;
            op[0] = (int8_t)((int32_t)((top0 * nyf + bot0 * yf + 8192u) >> 14) - 128);

            const uint32_t top1 = (r0[tx0 + 1] * nxf + r0[tx1 + 1] * xf + 8192u) >> 14;
            const uint32_t bot1 = (r1[tx0 + 1] * nxf + r1[tx1 + 1] * xf + 8192u) >> 14;
            op[1] = (int8_t)((int32_t)((top1 * nyf + bot1 * yf + 8192u) >> 14) - 128);

            const uint32_t top2 = (r0[tx0 + 2] * nxf + r0[tx1 + 2] * xf + 8192u) >> 14;
            const uint32_t bot2 = (r1[tx0 + 2] * nxf + r1[tx1 + 2] * xf + 8192u) >> 14;
            op[2] = (int8_t)((int32_t)((top2 * nyf + bot2 * yf + 8192u) >> 14) - 128);
        }
        memcpy(dst, out_row, sizeof(out_row));
        dst += sizeof(out_row);
    }
}

/* ── HTML — minified, in flash ─────────────────────────────────────────── */
static const char PG[] PROGMEM = R"rawliteral(<!DOCTYPE html><html><head><meta charset=UTF-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Smart Dustbin AI</title><style>*{box-sizing:border-box;margin:0;padding:0}body{background:#0a0e17;color:#f8fafc;font-family:system-ui;text-align:center;padding:16px 10px}h1{font-size:22px;font-weight:800;margin-bottom:4px}.p{display:inline-flex;align-items:center;gap:5px;background:#10b98118;color:#10b981;border:1px solid #10b98133;padding:3px 12px;border-radius:20px;font-size:11px;font-weight:700;margin-bottom:12px}.d{width:7px;height:7px;background:#10b981;border-radius:50%}.x{max-width:360px;margin:0 auto}.c{background:#161f30;border:1px solid #223049;border-radius:14px;padding:10px;margin-bottom:12px}img{width:100%;border-radius:8px;display:none;border:1px solid #223049}.ph{height:100px;display:flex;align-items:center;justify-content:center;border-radius:8px;background:#0f1724;border:1px dashed #223049;color:#64748b;font-size:12px}.b{background:#2563eb;color:#fff;border:0;padding:8px;border-radius:7px;font-size:12px;font-weight:700;cursor:pointer;width:100%;margin-top:8px}.r{background:#161f30;border:1px solid #223049;border-radius:16px;padding:16px 14px}.l{font-size:10px;font-weight:700;letter-spacing:1.5px;color:#64748b;text-transform:uppercase;margin-bottom:6px}.v{font-size:26px;font-weight:900;min-height:32px;margin-bottom:3px}.u{font-size:12px;color:#94a3b8;margin-bottom:10px;min-height:16px}.bb{background:#0a0e17;height:8px;border-radius:8px;overflow:hidden;border:1px solid #223049;margin-bottom:10px}.bf{height:100%;width:0;border-radius:8px}.g{display:grid;grid-template-columns:1fr 1fr;gap:8px;border-top:1px solid #223049;padding-top:10px}.s{background:#0f1724;padding:6px;border-radius:8px;font-size:10px;color:#64748b;font-weight:700;text-transform:uppercase}.sv{font-size:14px;font-weight:800;color:#f8fafc;margin-top:1px}</style></head><body><div class=x><h1>Smart Dustbin AI</h1><div class=p><span class=d></span>ONLINE</div><div class=c><div class=ph id=ph>Tap to check camera</div><img id=im alt=cam><button class=b onclick="S(this)">Load Camera View</button></div><div class=r><div class=l>Active Bin</div><div class=v id=v style=color:#f59e0b>WAITING...</div><div class=u id=u>Present waste to camera</div><div class=bb><div class=bf id=bf></div></div><div class=g><div class=s>Speed<div class=sv id=tm>--</div></div><div class=s>Bin<div class=sv id=bn>--</div></div></div></div></div><script>var G=id=>document.getElementById(id),im=G('im'),ph=G('ph'),v=G('v'),u=G('u'),bf=G('bf'),bn=G('bn'),tm=G('tm'),F=0,lk=-1,lc=-1,lt=-1;function S(e){e.textContent='...';var i=new Image;i.onload=function(){im.src=i.src;im.style.display='block';ph.style.display='none';e.textContent='Refresh'};i.onerror=function(){e.textContent='Retry'};i.src='/c?'+Date.now()}function P(){if(F||document.hidden)return;F=1;fetch('/s',{cache:'no-store'}).then(function(r){return r.json()}).then(function(d){if(d.k===lk&&d.c===lc&&d.t===lt)return;lk=d.k;lc=d.c;lt=d.t;tm.textContent=d.t+'ms';bf.style.width=d.c+'%';if(d.k==1){v.textContent='RECYCLABLE';v.style.color=bf.style.background='#38bdf8';u.textContent=d.c+'%';bn.textContent='BLUE';bn.style.color='#38bdf8'}else if(d.k==2){v.textContent='NON-RECYCLABLE';v.style.color=bf.style.background='#22c55e';u.textContent=d.c+'%';bn.textContent='GREEN';bn.style.color='#22c55e'}else{v.textContent='SEARCHING...';v.style.color=bf.style.background='#f59e0b';u.textContent='Idle';bn.textContent='--';bn.style.color='#64748b'}}).catch(function(){}).finally(function(){F=0})}document.addEventListener('visibilitychange',function(){if(!document.hidden)P()});P();setInterval(P,500)</script></body></html>)rawliteral";

/* ── Handlers (executed on Core 0 webTask) ─────────────────────────────── */
static void hRoot() {
    srv.send_P(200, PSTR("text/html;charset=utf-8"), PG, sizeof(PG) - 1);
}

static void hCapture() {
    if (!ready || !cam_mtx) {
        srv.send_P(503, PSTR("text/plain"), "wait", 4);
        return;
    }
    uint8_t *j = nullptr;
    size_t jl = 0;
    bool ok = false;

    if (xSemaphoreTake(cam_mtx, pdMS_TO_TICKS(1500)) == pdTRUE) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (fb) {
            ok = frame2jpg(fb, 25, &j, &jl);
            esp_camera_fb_return(fb);
        }
        xSemaphoreGive(cam_mtx);
    } else {
        srv.send_P(503, PSTR("text/plain"), "busy", 4);
        return;
    }

    if (ok && j) {
        srv.sendHeader(F("Cache-Control"), F("no-store"));
        srv.send_P(200, PSTR("image/jpeg"), (const char *)j, jl);
        free(j);
    } else {
        if (j) free(j);
        srv.send_P(500, PSTR("text/plain"), "fail", 4);
    }
}

static void hStatus() {
    const uint32_t w = __atomic_load_n(&telem_word, __ATOMIC_ACQUIRE);
    char b[32];
    const int n = snprintf(b, sizeof(b), "{\"k\":%lu,\"c\":%lu,\"t\":%lu}",
                           (unsigned long)(w & 0xFFu),
                           (unsigned long)((w >> 8) & 0xFFu),
                           (unsigned long)(w >> 16));
    srv.sendHeader(F("Cache-Control"), F("no-store"));
    srv.send_P(200, PSTR("application/json"), b, (size_t)n);
}

static void webTask(void *) {
    for (;;) {
        if (__atomic_load_n(&wifi_up, __ATOMIC_RELAXED)) {
            srv.handleClient();
        }
        vTaskDelay(pdMS_TO_TICKS(2));
    }
}

/* ── Setup ─────────────────────────────────────────────────────────────── */
void setup() {
    pinMode(4, OUTPUT);
    digitalWrite(4, LOW); // Keep onboard flash LED off
    setCpuFrequencyMhz(240);
    Serial.begin(115200);
    delay(200);
    Serial.println("\n== Smart Dustbin AI ==");

    if (esp_camera_init(&cam_cfg) != ESP_OK) { Serial.println("CAM FAIL"); return; }
    sensor_t *s = esp_camera_sensor_get();
    if (s) {
        s->set_brightness(s, 1); s->set_contrast(s, 1); s->set_whitebal(s, 1);
        s->set_awb_gain(s, 1);   s->set_exposure_ctrl(s, 1); s->set_gain_ctrl(s, 1);
        if (s->set_aec2) s->set_aec2(s, 1);
    }

    init_resize_lut();
    cam_mtx = xSemaphoreCreateMutex();
    if (!cam_mtx) { Serial.println("MTX FAIL"); return; }

    ei_in = ei_tflite_get_persistent_input(ei_default_impulse.impulse);
    if (!ei_in || ei_in->type != kTfLiteInt8 ||
        ei_in->bytes < (size_t)EI_W * EI_H * 3 ||
        ei_in->params.zero_point != -128 ||
        fabsf(ei_in->params.scale - 0.003921568859368563f) > 1e-5f) {
        Serial.println("NN FAIL");
        return;
    }
    ready = true;

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.setAutoReconnect(true);
    WiFi.onEvent([](WiFiEvent_t ev, WiFiEventInfo_t info) {
        if (ev == ARDUINO_EVENT_WIFI_STA_GOT_IP) {
            __atomic_store_n(&wifi_up, true, __ATOMIC_RELEASE);
            Serial.printf("\nhttp://%s\n", IPAddress(info.got_ip.ip_info.ip.addr).toString().c_str());
        } else if (ev == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) {
            __atomic_store_n(&wifi_up, false, __ATOMIC_RELEASE);
        }
    });
    WiFi.begin(SSID, PASS);

    for (int i = 0; i < 20 && !__atomic_load_n(&wifi_up, __ATOMIC_RELAXED); i++) { delay(500); Serial.print('.'); }
    if (!__atomic_load_n(&wifi_up, __ATOMIC_RELAXED)) Serial.println("\nWiFi pending");

    srv.on("/", hRoot);
    srv.on("/c", hCapture);
    srv.on("/s", hStatus);
    srv.begin();
    xTaskCreatePinnedToCore(webTask, "web", 8192, nullptr, 2, nullptr, 0);

    Serial.println("GO");
}

/* ── Loop (dedicated to AI inference on Core 1) ────────────────────────── */
void loop() {
    if (!ready) { delay(10); return; }

    bool got_frame = false;
    if (xSemaphoreTake(cam_mtx, pdMS_TO_TICKS(500)) == pdTRUE) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (fb) {
            if (fb->format == PIXFORMAT_RGB565 && fb->width == W && fb->height == H) {
                rgb565_crop_resize_i8(fb->buf, ei_in->data.int8);
                got_frame = true;
            }
            esp_camera_fb_return(fb);
        }
        xSemaphoreGive(cam_mtx);
    }
    if (!got_frame) { delay(1); return; }

    float probs[EI_CLASSIFIER_LABEL_COUNT] = {0};
    uint16_t ms = 0;
    if (ei_tflite_invoke_persistent_i8(ei_default_impulse.impulse, probs, &ms) != EI_IMPULSE_OK) {
        delay(1);
        return;
    }

    float rv = 0.0f, nv = 0.0f;
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        const float v = probs[i];
        if (ei_classifier_inferencing_categories[i][0] == 'r') rv = v;
        else                                                   nv = fmaxf(nv, v);
    }

    // Fast-attack (>=80% instant), 2-frame debounce (60-79%), 5% hysteresis hold (>=55%)
    static uint8_t active_st = 0, cand_st = 0, streak = 0;
    uint8_t raw_st = 0;
    float top_p = nv;
    if      (rv >= 0.60f && rv > nv) { raw_st = 1; top_p = rv; }
    else if (nv >= 0.60f && nv > rv) { raw_st = 2; top_p = nv; }

    const float hold_p = (active_st == 1) ? rv : (active_st == 2 ? nv : 0.0f);
    if (active_st != 0 && hold_p < 0.55f) active_st = 0;

    if (raw_st != 0) {
        if (top_p >= 0.80f) {
            active_st = raw_st;
            cand_st = raw_st;
            streak = 2;
        } else {
            streak = (cand_st == raw_st) ? (streak < 255 ? (uint8_t)(streak + 1) : 255) : 1;
            cand_st = raw_st;
            if (streak >= 2) active_st = raw_st;
        }
    } else {
        cand_st = 0;
        streak = 0;
    }

    const uint8_t st = active_st;
    const float shown_p = (st == 1) ? rv : (st == 2 ? nv : fmaxf(rv, nv));
    const uint8_t conf = (uint8_t)(shown_p * 100.0f);

    const uint32_t packed = (uint32_t)st | ((uint32_t)conf << 8) | ((uint32_t)ms << 16);
    __atomic_store_n(&telem_word, packed, __ATOMIC_RELEASE);

    Serial.printf("%c %u%% %ums\n", st == 1 ? 'R' : st == 2 ? 'N' : '-', conf, ms);

    // Servo hooks: if (st==1) {blue} else if (st==2) {green}
    delay(1);
}
