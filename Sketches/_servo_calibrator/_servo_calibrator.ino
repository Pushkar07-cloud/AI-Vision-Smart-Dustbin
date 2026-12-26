/*  Smart Dustbin — Servo Position Calibrator (ESP32 DevKit V1)
 *  Matches _esp32_controller.ino: Direct 14-bit 50 Hz PWM on D13 (500..2500 us).
 *  Open Serial Monitor @ 115200 baud (Newline or Both NL & CR). */

#include <Arduino.h>
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static constexpr uint8_t  PIN_SERVO    = 13;
static constexpr uint16_t SERVO_MIN_US = 500;
static constexpr uint16_t SERVO_MAX_US = 2500;

static uint8_t cur_angle  = 100;
static uint8_t save_home  = 100;
static uint8_t save_blue  = 60;
static uint8_t save_green = 140;

static void moveServo(uint8_t deg) {
    if (deg > 180) deg = 180;
    cur_angle = deg;
    const uint32_t us = SERVO_MIN_US + ((uint32_t)deg * (SERVO_MAX_US - SERVO_MIN_US)) / 180u;
    const uint32_t duty14 = (us * 16384u) / 20000u;
    ledcWrite(PIN_SERVO, duty14);
    Serial.printf("-> Servo at %u deg (%lu us)\n", cur_angle, (unsigned long)us);
}

static void printSummary() {
    Serial.println("\n--- Saved Angles (copy to _esp32_controller.ino) ---");
    Serial.printf("static constexpr uint8_t  ANGLE_HOME           = %u;\n", save_home);
    Serial.printf("static constexpr uint8_t  ANGLE_RECYCLABLE     = %u;  // Blue\n", save_blue);
    Serial.printf("static constexpr uint8_t  ANGLE_NON_RECYCLABLE = %u;  // Green\n", save_green);
    Serial.println("----------------------------------------------------");
}

static void printHelp() {
    Serial.println("\nCommands:");
    Serial.println("  <0-180>   Move directly to angle (e.g. 130, 115, 145)");
    Serial.println("  + / -     Step +5 deg / -5 deg");
    Serial.println("  ++ / --   Fine-tune +1 deg / -1 deg");
    Serial.println("  H / B / G Jump to saved Home / Blue / Green");
    Serial.println("  SH / SB / SG  Save current angle as Home / Blue / Green");
    Serial.println("  SWEEP     Slow sweep 100..160 deg to watch positions");
    Serial.println("  P         Print copy-paste config");
}

static void handleCmd(char *cmd) {
    while (*cmd == ' ' || *cmd == '\t') cmd++;
    for (char *p = cmd; *p; p++) *p = (char)toupper((unsigned char)*p);
    if (!*cmd) return;

    if (strcmp(cmd, "++") == 0) {
        moveServo(cur_angle < 180 ? cur_angle + 1 : 180);
    } else if (strcmp(cmd, "--") == 0) {
        moveServo(cur_angle > 0 ? cur_angle - 1 : 0);
    } else if (strcmp(cmd, "+") == 0) {
        moveServo(cur_angle <= 175 ? cur_angle + 5 : 180);
    } else if (strcmp(cmd, "-") == 0) {
        moveServo(cur_angle >= 5 ? cur_angle - 5 : 0);
    } else if (strcmp(cmd, "H") == 0) {
        moveServo(save_home);
    } else if (strcmp(cmd, "B") == 0 || strcmp(cmd, "L") == 0) {
        moveServo(save_blue);
    } else if (strcmp(cmd, "G") == 0 || strcmp(cmd, "R") == 0) {
        moveServo(save_green);
    } else if (strcmp(cmd, "SH") == 0) {
        save_home = cur_angle;
        printSummary();
    } else if (strcmp(cmd, "SB") == 0) {
        save_blue = cur_angle;
        printSummary();
    } else if (strcmp(cmd, "SG") == 0) {
        save_green = cur_angle;
        printSummary();
    } else if (strcmp(cmd, "P") == 0) {
        printSummary();
    } else if (strcmp(cmd, "SWEEP") == 0) {
        Serial.println("Sweeping 100 -> 160 -> 100...");
        for (int a = 100; a <= 160; a += 5) { moveServo((uint8_t)a); delay(500); }
        for (int a = 155; a >= 100; a -= 5) { moveServo((uint8_t)a); delay(500); }
        moveServo(save_home);
    } else if (isdigit((unsigned char)cmd[0])) {
        int a = atoi(cmd);
        moveServo((uint8_t)constrain(a, 0, 180));
    } else {
        printHelp();
    }
}

void setup() {
    Serial.begin(115200);
    ledcAttach(PIN_SERVO, 50, 14);
    delay(300);
    Serial.println("\n== Servo Position Calibrator (D13) ==");
    moveServo(save_home);
    printHelp();
    printSummary();
}

static char rx[32];
static uint8_t rx_len = 0;

void loop() {
    while (Serial.available()) {
        char ch = (char)Serial.read();
        if (ch == '\r' || ch == '\n') {
            if (rx_len > 0) {
                rx[rx_len] = '\0';
                handleCmd(rx);
                rx_len = 0;
            }
        } else if (rx_len < sizeof(rx) - 1) {
            rx[rx_len++] = ch;
        }
    }
    delay(5);
}
