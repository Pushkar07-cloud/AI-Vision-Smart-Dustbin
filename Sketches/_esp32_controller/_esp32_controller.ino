/*  Smart Dustbin AI — Main Controller (ESP32 DevKit V1)
 *  Interfaces: ESP32-CAM UART2 (RX2=16, TX2=17), HC-SR04 (TRIG=5, ECHO=18),
 *  Native 14-bit PWM on D13 -> MG996R (+ optional PCA9685 I2C SDA=21, SCL=22). */

#include <Arduino.h>
#include <Wire.h>
#include <esp_timer.h>
#include <stdlib.h>
#include <string.h>

// ── Pin Definitions ────────────────────────────────────────────────────────
static constexpr uint8_t PIN_CAM_RX       = 16; // Connect to ESP32-CAM U0T
static constexpr uint8_t PIN_CAM_TX       = 17; // Connect to ESP32-CAM U0R
static constexpr uint8_t PIN_US_TRIG      = 5;  // HC-SR04 TRIG
static constexpr uint8_t PIN_US_ECHO      = 18; // HC-SR04 ECHO (via 1k + 2k divider)
static constexpr uint8_t PIN_I2C_SDA      = 21; // Optional PCA9685 SDA
static constexpr uint8_t PIN_I2C_SCL      = 22; // Optional PCA9685 SCL
static constexpr uint8_t PIN_SERVO_DIRECT = 13; // Direct 14-bit PWM -> Servo signal
static constexpr uint8_t PIN_LED          = 2;  // Onboard status LED

// ── Servo Tuning (edit angles here after testing A <deg> in Serial) ────────
static constexpr uint8_t  PCA_ADDR             = 0x40;
static constexpr uint8_t  SERVO_CH             = 0;
static constexpr uint16_t SERVO_MIN_US         = 500;
static constexpr uint16_t SERVO_MAX_US         = 2500;
static constexpr uint8_t  ANGLE_HOME           = 100;  // Neutral closed/center
static constexpr uint8_t  ANGLE_RECYCLABLE     = 60;   // Blue bin tilt (100 - 40)
static constexpr uint8_t  ANGLE_NON_RECYCLABLE = 140;  // Green bin tilt (100 + 40)

// ── Sorting & Sensor Timing ────────────────────────────────────────────────
static constexpr float    DETECT_DIST_CM      = 15.0f; // Trigger threshold
static constexpr float    CLEAR_DIST_CM       = 20.0f; // Hysteresis release
static constexpr uint32_t DETECT_DELAY_MS     = 1000;  // Wait 1s after item placed on plate
static constexpr uint32_t US_PING_INTERVAL_MS = 50;
static constexpr uint32_t CAM_STALE_MS        = 1500;
static constexpr uint32_t SERVO_STEP_MS       = 15;
static constexpr int8_t   SERVO_STEP_DEG      = 5;     // ~200 ms per 65 deg throw
static constexpr uint32_t HOLD_OPEN_MS        = 950;
static constexpr uint32_t SETTLE_COOLDOWN_MS  = 600;
static constexpr uint32_t REARM_TIMEOUT_MS    = 2500;

static bool require_ultrasonic = true; // Toggle live via Serial: G0 / G1

// ── PCA9685 Optional I2C Driver + Direct 14-Bit LEDC Servo PWM ─────────────
static constexpr uint8_t REG_MODE1     = 0x00;
static constexpr uint8_t REG_MODE2     = 0x01;
static constexpr uint8_t REG_LED0_ON_L = 0x06;
static constexpr uint8_t REG_PRE_SCALE = 0xFE;

static uint8_t  pca_addr      = PCA_ADDR;
static uint8_t  pca_last_err  = 0;
static bool     pca_ok        = false;
static uint8_t  current_angle = ANGLE_HOME;
static uint16_t last_ticks    = 0xFFFF;
static uint16_t last_duty14   = 0xFFFF;

static bool pcaWriteReg(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(pca_addr);
    Wire.write(reg);
    Wire.write(val);
    return Wire.endTransmission() == 0;
}

static bool pcaReadReg(uint8_t reg, uint8_t *val) {
    Wire.beginTransmission(pca_addr);
    Wire.write(reg);
    if (Wire.endTransmission(true) != 0) return false;
    if (Wire.requestFrom((int)pca_addr, 1) != 1) return false;
    *val = Wire.read();
    return true;
}

static uint8_t pcaScanAddr() {
    Wire.beginTransmission(PCA_ADDR);
    pca_last_err = Wire.endTransmission();
    if (pca_last_err == 0) return PCA_ADDR;
    if (pca_last_err != 2) return 0; // Skip alternate scan on bus timeout (err==5)
    for (uint8_t addr = 0x41; addr <= 0x7F; addr++) {
        if (addr == 0x70) continue;
        Wire.beginTransmission(addr);
        if (Wire.endTransmission() == 0) return addr;
    }
    return 0;
}

static bool pcaInit50Hz() {
    const uint8_t found = pcaScanAddr();
    if (found == 0) return false;
    pca_addr = found;

    uint8_t oldmode = 0;
    if (!pcaReadReg(REG_MODE1, &oldmode)) return false;

    if (!pcaWriteReg(REG_MODE1, (oldmode & 0x7F) | 0x10)) return false;
    if (!pcaWriteReg(REG_PRE_SCALE, 121)) return false;
    if (!pcaWriteReg(REG_MODE1, oldmode & 0xEF)) return false;
    delay(5);
    if (!pcaWriteReg(REG_MODE1, (oldmode & 0xEF) | 0xA0)) return false;
    if (!pcaWriteReg(REG_MODE2, 0x04)) return false;
    last_ticks = 0xFFFF;
    return true;
}

static void servoWriteAngle(uint8_t angle) {
    if (angle > 180) angle = 180;
    current_angle = angle;
    const uint32_t us = SERVO_MIN_US + ((uint32_t)angle * (SERVO_MAX_US - SERVO_MIN_US)) / 180U;
    const uint16_t duty14 = (uint16_t)((us * 16384UL + 10000UL) / 20000UL);
    if (duty14 != last_duty14) {
        ledcWrite(PIN_SERVO_DIRECT, duty14);
        last_duty14 = duty14;
    }

    if (!pca_ok) return;
    const uint16_t ticks = (uint16_t)((us * 4096UL + 10000UL) / 20000UL);
    if (ticks == last_ticks) return;

    Wire.beginTransmission(pca_addr);
    Wire.write((uint8_t)(REG_LED0_ON_L + 4U * SERVO_CH));
    Wire.write((uint8_t)0);
    Wire.write((uint8_t)0);
    Wire.write((uint8_t)(ticks & 0xFF));
    Wire.write((uint8_t)((ticks >> 8) & 0x0F));
    if (Wire.endTransmission() == 0) {
        last_ticks = ticks;
    } else {
        pca_ok = false;
    }
}

// ── Non-Blocking Interrupt Ultrasonic (HC-SR04) ────────────────────────────
static portMUX_TYPE      echo_mux     = portMUX_INITIALIZER_UNLOCKED;
static volatile int64_t  echo_rise_us = 0;
static volatile uint32_t echo_dur_us  = 0;
static volatile bool     echo_ready   = false;

static float    us_hist[3]       = {999.0f, 999.0f, 999.0f};
static uint8_t  us_hist_idx      = 0;
static float    us_dist_cm       = 999.0f;
static bool     us_object_near   = false;
static bool     us_ever_echoed   = false;
static bool     ping_answered    = false;
static uint32_t last_us_ping_ms  = 0;
static uint8_t  us_miss_count    = 0;

void IRAM_ATTR echoISR() {
    const int64_t now = esp_timer_get_time();
    portENTER_CRITICAL_ISR(&echo_mux);
    if (digitalRead(PIN_US_ECHO) == HIGH) {
        echo_rise_us = now;
    } else if (echo_rise_us > 0) {
        const int64_t dt = now - echo_rise_us;
        echo_rise_us = 0;
        if (dt >= 100 && dt <= 26000) {
            echo_dur_us = (uint32_t)dt;
            echo_ready = true;
        }
    }
    portEXIT_CRITICAL_ISR(&echo_mux);
}

static float median3(float a, float b, float c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    return (a > b) ? a : b;
}

static void updateUltrasonic(uint32_t now_ms) {
    uint32_t dur = 0;
    bool got = false;
    portENTER_CRITICAL(&echo_mux);
    if (echo_ready) {
        dur = echo_dur_us;
        echo_ready = false;
        got = true;
    }
    portEXIT_CRITICAL(&echo_mux);

    if (got) {
        ping_answered = true;
        us_ever_echoed = true;
        us_miss_count = 0;
        const float cm = dur * 0.01715f;
        us_hist[us_hist_idx] = cm;
        us_hist_idx = (us_hist_idx + 1) % 3;
        us_dist_cm = median3(us_hist[0], us_hist[1], us_hist[2]);
        us_object_near = us_object_near ? (us_dist_cm <= CLEAR_DIST_CM)
                                        : (us_dist_cm <= DETECT_DIST_CM);
    }

    if (now_ms - last_us_ping_ms >= US_PING_INTERVAL_MS) {
        if (!ping_answered && last_us_ping_ms != 0 && ++us_miss_count >= 5) {
            us_dist_cm = 999.0f;
            us_object_near = false;
            us_hist[0] = us_hist[1] = us_hist[2] = 999.0f;
        }
        ping_answered = false;
        last_us_ping_ms = now_ms;
        portENTER_CRITICAL(&echo_mux);
        echo_rise_us = 0;
        echo_ready = false;
        portEXIT_CRITICAL(&echo_mux);

        digitalWrite(PIN_US_TRIG, LOW);
        delayMicroseconds(2);
        digitalWrite(PIN_US_TRIG, HIGH);
        delayMicroseconds(10);
        digitalWrite(PIN_US_TRIG, LOW);
    }
}

// ── ESP32-CAM UART2 Parser ("R 95% 890ms" / "N 91% 895ms" / "- 52% 890ms") ─
static char     cam_rx_buf[64];
static uint8_t  cam_rx_len         = 0;
static bool     cam_rx_drop        = false;
static char     cam_class          = '-';
static uint8_t  cam_conf           = 0;
static uint16_t cam_ms             = 0;
static uint32_t cam_rx_ms          = 0;
static uint32_t cam_valid_after_ms = 0;

static void parseCamLine(const char *line, uint32_t now_ms) {
    if ((line[0] == 'R' || line[0] == 'N' || line[0] == '-') && line[1] == ' ') {
        unsigned pct = 0, inf = 0;
        if (sscanf(line + 2, "%u%% %ums", &pct, &inf) == 2 && pct <= 100) {
            cam_class = line[0];
            cam_conf  = (uint8_t)pct;
            cam_ms    = (uint16_t)inf;
            cam_rx_ms = now_ms;
            return;
        }
    }
    if (strncmp(line, "http://", 7) == 0 || strncmp(line, "AP:", 3) == 0 ||
        strstr(line, "FAIL") || strcmp(line, "GO") == 0) {
        Serial.printf("[CAM] %s\n", line);
    }
}

static void pollCamUart(uint32_t now_ms) {
    while (Serial2.available()) {
        const char ch = (char)Serial2.read();
        if (ch == '\r' || ch == '\n') {
            if (!cam_rx_drop && cam_rx_len > 0) {
                cam_rx_buf[cam_rx_len] = '\0';
                parseCamLine(cam_rx_buf, now_ms);
            }
            cam_rx_len = 0;
            cam_rx_drop = false;
        } else if ((uint8_t)ch < 0x20 || (uint8_t)ch > 0x7E) {
            continue;
        } else if (!cam_rx_drop && cam_rx_len < sizeof(cam_rx_buf) - 1) {
            cam_rx_buf[cam_rx_len++] = ch;
        } else {
            cam_rx_drop = true;
        }
    }
}

// ── Non-Blocking Servo & Segregation State Machine ─────────────────────────
enum SortState : uint8_t {
    ST_IDLE = 0,
    ST_MOVING_OUT,
    ST_HOLD_OPEN,
    ST_RETURNING_HOME,
    ST_COOLDOWN,
    ST_MANUAL
};

static SortState state           = ST_IDLE;
static uint8_t   target_angle    = ANGLE_HOME;
static uint32_t  last_servo_ms   = 0;
static uint32_t  hold_until_ms   = 0;
static uint32_t  cooldown_min_ms = 0;
static uint32_t  cooldown_max_ms = 0;
static uint32_t  us_near_since_ms = 0;
static uint32_t  last_diag_ms    = 0;

static void startSort(char bin, uint32_t now_ms, const char *src) {
    us_near_since_ms = 0;
    target_angle = (bin == 'R') ? ANGLE_RECYCLABLE : ANGLE_NON_RECYCLABLE;
    state = ST_MOVING_OUT;
    last_servo_ms = now_ms - SERVO_STEP_MS;
    digitalWrite(PIN_LED, HIGH);
    Serial.printf("[SORT] %s (%s) -> %s BIN (%u deg) | US=%.1fcm CAM=%u%%\n",
                  src, bin == 'R' ? "RECYCLABLE" : "NON-RECYCLABLE",
                  bin == 'R' ? "BLUE" : "GREEN", target_angle, us_dist_cm, cam_conf);
}

static bool stepServoToward(uint8_t dest, uint32_t now_ms) {
    if (current_angle == dest) return true;
    if (now_ms - last_servo_ms < SERVO_STEP_MS) return false;
    last_servo_ms = now_ms;

    int next = current_angle;
    if (next < dest) {
        next += SERVO_STEP_DEG;
        if (next > dest) next = dest;
    } else {
        next -= SERVO_STEP_DEG;
        if (next < dest) next = dest;
    }
    servoWriteAngle((uint8_t)next);
    return (current_angle == dest);
}

static void updateSortMachine(uint32_t now_ms) {
    switch (state) {
        case ST_IDLE: {
            if (require_ultrasonic) {
                if (!us_object_near) {
                    us_near_since_ms = 0;
                    break;
                }
                if (us_near_since_ms == 0) {
                    us_near_since_ms = now_ms;
                }
                if (now_ms - us_near_since_ms < DETECT_DELAY_MS) {
                    break;
                }
            }
            const bool cam_fresh = (cam_class == 'R' || cam_class == 'N') &&
                                   (cam_rx_ms != 0) &&
                                   ((int32_t)(cam_rx_ms - cam_valid_after_ms) >= 0) &&
                                   (now_ms - cam_rx_ms <= CAM_STALE_MS);
            if (cam_fresh) {
                startSort(cam_class, now_ms, "AUTO");
            }
            break;
        }
        case ST_MOVING_OUT:
            if (stepServoToward(target_angle, now_ms)) {
                state = ST_HOLD_OPEN;
                hold_until_ms = now_ms + HOLD_OPEN_MS;
            }
            break;

        case ST_HOLD_OPEN:
            if ((int32_t)(now_ms - hold_until_ms) >= 0) {
                target_angle = ANGLE_HOME;
                state = ST_RETURNING_HOME;
            }
            break;

        case ST_RETURNING_HOME:
            if (stepServoToward(ANGLE_HOME, now_ms)) {
                digitalWrite(PIN_LED, LOW);
                cam_class = '-';
                cam_valid_after_ms = now_ms + SETTLE_COOLDOWN_MS;
                cooldown_min_ms = now_ms + SETTLE_COOLDOWN_MS;
                cooldown_max_ms = now_ms + REARM_TIMEOUT_MS;
                state = ST_COOLDOWN;
            }
            break;

        case ST_COOLDOWN: {
            const bool settled = ((int32_t)(now_ms - cooldown_min_ms) >= 0);
            const bool cleared = !require_ultrasonic || !us_object_near ||
                                 ((int32_t)(now_ms - cooldown_max_ms) >= 0);
            if (settled && cleared) {
                state = ST_IDLE;
            }
            break;
        }
        case ST_MANUAL:
            break;
    }
}

// ── USB Serial Diagnostic & Manual Test Commands ───────────────────────────
static char     usb_rx_buf[32];
static uint8_t  usb_rx_len     = 0;
static uint32_t usb_last_rx_ms = 0;

static void handleUsbCommand(char *cmd, uint32_t now_ms) {
    while (*cmd == ' ' || *cmd == '\t') cmd++;
    for (char *p = cmd; *p; p++) *p = (char)toupper((unsigned char)*p);
    if (!*cmd) return;

    if (strcmp(cmd, "R") == 0) {
        startSort('R', now_ms, "MANUAL");
    } else if (strcmp(cmd, "N") == 0) {
        startSort('N', now_ms, "MANUAL");
    } else if (strcmp(cmd, "H") == 0 || strcmp(cmd, "HOME") == 0) {
        state = ST_IDLE;
        target_angle = ANGLE_HOME;
        servoWriteAngle(ANGLE_HOME);
        digitalWrite(PIN_LED, LOW);
        Serial.printf("[CMD] HOME %u deg (AUTO active)\n", ANGLE_HOME);
    } else if (strcmp(cmd, "G0") == 0) {
        require_ultrasonic = false;
        Serial.println("[CMD] Ultrasonic gate OFF (vision-only)");
    } else if (strcmp(cmd, "G1") == 0) {
        require_ultrasonic = true;
        Serial.println("[CMD] Ultrasonic gate ON");
    } else if (cmd[0] == 'A' && (cmd[1] == ' ' || isdigit((unsigned char)cmd[1]))) {
        int a = atoi(cmd[1] == ' ' ? cmd + 2 : cmd + 1);
        a = constrain(a, 0, 180);
        state = ST_MANUAL;
        servoWriteAngle((uint8_t)a);
        Serial.printf("[CMD] Manual servo=%d deg (send H to resume AUTO)\n", a);
    } else if (strcmp(cmd, "S") == 0) {
        Serial.printf("[STAT] PCA=%s(0x%02X) Angle=%u US=%.1fcm(%s) CAM=%c(%u%% %ums) Gate=%s\n",
                      pca_ok ? "OK" : "ERR", pca_addr, current_angle, us_dist_cm,
                      us_object_near ? "NEAR" : "CLEAR", cam_class, cam_conf, cam_ms,
                      require_ultrasonic ? "ON" : "OFF");
    } else {
        Serial.println("[CMD] Keys: R | N | H | A <0-180> | G0 | G1 | S");
    }
}

static void pollUsbSerial(uint32_t now_ms) {
    while (Serial.available()) {
        const char ch = (char)Serial.read();
        if (ch == '\r' || ch == '\n') {
            if (usb_rx_len > 0) {
                usb_rx_buf[usb_rx_len] = '\0';
                handleUsbCommand(usb_rx_buf, now_ms);
                usb_rx_len = 0;
            }
        } else if (usb_rx_len < sizeof(usb_rx_buf) - 1) {
            usb_rx_buf[usb_rx_len++] = ch;
            usb_last_rx_ms = now_ms;
        }
    }
    if (usb_rx_len > 0 && (now_ms - usb_last_rx_ms >= 80)) {
        usb_rx_buf[usb_rx_len] = '\0';
        handleUsbCommand(usb_rx_buf, now_ms);
        usb_rx_len = 0;
    }
}

void setup() {
    Serial.begin(115200);
    Serial2.setRxBufferSize(256);
    Serial2.begin(115200, SERIAL_8N1, PIN_CAM_RX, PIN_CAM_TX);

    pinMode(PIN_LED, OUTPUT);
    digitalWrite(PIN_LED, LOW);

    pinMode(PIN_US_TRIG, OUTPUT);
    digitalWrite(PIN_US_TRIG, LOW);
    pinMode(PIN_US_ECHO, INPUT);
    attachInterrupt(digitalPinToInterrupt(PIN_US_ECHO), echoISR, CHANGE);

    const bool pwm_ok = ledcAttach(PIN_SERVO_DIRECT, 50, 14);

    Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
    Wire.setClock(100000);
    Wire.setTimeOut(10);
    pca_ok = pcaInit50Hz();
    servoWriteAngle(ANGLE_HOME);

    Serial.println("\n== Smart Dustbin Controller (ESP32 DevKit V1) ==");
    Serial.printf("Servo Direct D%u: %s | PCA9685 @ 0x%02X: %s (err=%u) | Gate: %s\n",
                  PIN_SERVO_DIRECT, pwm_ok ? "OK" : "ERR",
                  pca_addr, pca_ok ? "OK" : "OFF", pca_last_err,
                  require_ultrasonic ? "US<=18cm + CAM" : "CAM only");
    Serial.println("USB Cmds: R | N | H | A <0-180> | G0 | G1 | S");
}

void loop() {
    const uint32_t now_ms = millis();

    pollUsbSerial(now_ms);
    pollCamUart(now_ms);
    updateUltrasonic(now_ms);
    updateSortMachine(now_ms);

    if (now_ms - last_diag_ms >= 5000) {
        last_diag_ms = now_ms;
        if (require_ultrasonic && !us_ever_echoed) {
            Serial.println("[WARN] HC-SR04 no echo yet on D5/D18 (send G0 for vision-only)");
        }
    }

    delay(2);
}
