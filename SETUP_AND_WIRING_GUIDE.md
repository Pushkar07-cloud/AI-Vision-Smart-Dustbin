# Smart Dustbin AI — Final Wiring Diagram & Portable Laptop Setup Kit

> **Exact Working Production Setup** (ESP32-CAM `GC2145` + ESP32 DevKit V1 + HC-SR04 + Direct `D13` MG996R Servo)

---

## 1. Final Working Connection Diagram

```text
+-----------------------------------------------------------------------+
|                       BREADBOARD POWER RAILS                          |
|                                                                       |
|  RED (+) RAIL  <-- DevKit VIN, ESP32-CAM 5V, HC-SR04 VCC              |
|  BLUE (-) RAIL <-- DevKit GND, ESP32-CAM GND, HC-SR04 GND,            |
|                    5V-6V Adapter (-), Servo Brown/Black (-)           |
+-----------------------------------------------------------------------+
        ^                               ^
        | (NEVER put 5-6V Adapter +     | (Unused Breadboard Row, e.g. Row 25)
        |  on Red + rail if Adapter=6V) |
        |                               +--- [5V-6V Adapter (+)] --- [Servo RED (+)]

+------------------------+                 +----------------------------+
|     ESP32-CAM          |                 |     ESP32 DevKit V1        |
|   (AI-Thinker + GC2145)|                 |   (Main Controller)        |
|                        |                 |                            |
|  5V  --> Red (+) rail  |                 |  VIN --> Red (+) rail      |
|  GND --> Blue (-) rail |                 |  GND --> Blue (-) rail     |
|                        |                 |                            |
|  U0T (TX) ------------>|---------------->|  D16 (RX2)                 |
|  U0R (RX) <------------|<----------------|  D17 (TX2)                 |
+------------------------+                 |                            |
                                           |  D5  ---> HC-SR04 TRIG     |
+------------------------+                 |  D18 <---[1k]-- HC-SR04 ECHO
|  HC-SR04 Ultrasonic    |                 |           |                |
|  VCC --> Red (+) rail  |                 |          [2k]              |
|  GND --> Blue (-) rail |                 |           |                |
+------------------------+                 |         Blue (-) GND       |
                                           |                            |
+------------------------+                 |  D13 ---> Servo ORANGE/YLW |
|  MG996R Servo Motor    |                 +----------------------------+
|  Red (+)   --> Row 25  |<-- 5V-6V Adapter (+)
|  Brown (-) --> Blue (-)|<-- 5V-6V Adapter (-)
|  Orange    --> DevKit D13
+------------------------+
```

---

## 2. Complete Pin-to-Pin Wiring Table

| Module | Pin | Connects To | Notes |
|---|---|---|---|
| **ESP32 DevKit V1** | `VIN` | Breadboard Red `(+)` rail | Supplies logic power when USB powered (or accepts 5V input) |
| **ESP32 DevKit V1** | `GND` | Breadboard Blue `(-)` rail | **Must** share same continuous rail strip as CAM, HC-SR04 & Adapter `(-)` |
| **ESP32-CAM** | `5V` | Breadboard Red `(+)` rail | Strictly `5.0V` |
| **ESP32-CAM** | `GND` | Breadboard Blue `(-)` rail | Keep `IO0` **disconnected** from GND during normal run |
| **ESP32-CAM** | `U0T` | **ESP32 `D16` (`RX2`)** | Never plug into `RX0`/`TX0` |
| **ESP32-CAM** | `U0R` | **ESP32 `D17` (`TX2`)** | Never plug into `RX0`/`TX0` |
| **HC-SR04** | `VCC` | Breadboard Red `(+)` rail | Needs 5V (`< 4.5V` weakens echo) |
| **HC-SR04** | `GND` | Breadboard Blue `(-)` rail | Common ground |
| **HC-SR04** | `TRIG` | **ESP32 `D5`** | Direct wire |
| **HC-SR04** | `ECHO` | **`1kΩ` → ESP32 `D18` + `2kΩ` → Blue `(-)`** | Protects 3.3V GPIO (`5V` → `3.33V`) |
| **MG996R Servo** | `Orange / Yellow` | **ESP32 `D13`** | Native 14-bit 50 Hz PWM |
| **MG996R Servo** | `Red` | **Unused Breadboard Row (e.g. Row 25) + Adapter `(+)`** | Same `a–e` or `f–j` side! Keep isolated from Red `(+)` rail |
| **MG996R Servo** | `Brown / Black` | **Breadboard Blue `(-)` rail + Adapter `(-)`** | Common ground required |

---

## 3. Power Options (Without Laptop)

1. **Recommended (Zero Rewiring):** Plug DevKit V1 USB cable into any **5V Phone Charger / Power Bank**, and keep your `5V–6V` Adapter powering the servo on Row 25 / Blue `(-)` rail.
2. **Single-Adapter Mode *(ONLY if adapter label is `5V >= 2A`, NEVER `6V`)*:** Connect `Adapter (+)` directly to Breadboard Red `(+)` rail along with Servo Red. If your adapter is `6V`, always keep DevKit/CAM/HC-SR04 on a separate `5V` USB power source.

---

## 4. Requirements for Running on Any New Laptop (Mac / Windows / Linux)

1. **Software:**
   - **Arduino IDE 2.x** (2.3+ recommended)
   - **USB-to-UART Driver:** Silicon Labs **CP210x VCP Driver** (needed on Windows / older Macs so `/dev/cu.usbserial-*` or `COMx` appears)
2. **ESP32 Board Package (IMPORTANT — Version `3.x` Required):**
   - Arduino IDE → **Settings / Preferences → Additional Boards Manager URLs**:
     `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
   - **Tools → Board → Boards Manager** → install **`esp32` by Espressif Systems v3.x** *(verified on `3.3.12`; **v2.x will NOT compile** `_esp32_controller.ino` because native `ledcAttach()` requires v3.x)*.
3. **Included Library (from this ZIP):**
   - Copy **`Libraries/final_project_inferencing/`** into **`Documents/Arduino/libraries/`** *(this custom version already contains all O3/DRAM-cached ESP-NN and persistent TFLite optimizations — do NOT replace with an unoptimized stock export)*.

---

## 5. Exact Arduino IDE Upload Settings

### Board A: ESP32-CAM (`Sketches/_final/_final.ino`)
> Unplug **`U0T` & `U0R`** from DevKit (`D16`/`D17`) and tie **`IO0 → GND`** during upload. If flashing through DevKit's CP2102 chip: tie `DevKit EN → GND` and wire `DevKit TX0 → CAM U0T`, `DevKit RX0 → CAM U0R`.
- **Board:** `ESP32 Dev Module` *(forces 115200 upload reliability over `AI Thinker ESP32-CAM`'s hardcoded 460800)*
- **Partition Scheme:** **`Huge APP (3MB No OTA/1MB SPIFFS)`** *(required — `1.9 MB` binary)*
- **PSRAM:** **`Enabled`** *(critical)*
- **CPU Frequency:** `240MHz (WiFi/BT)`
- **Upload Speed:** **`115200`**
- **Flash Mode:** `QIO` *(use `DIO` + `40MHz` if `verify flash chip connection` fails)*
- After upload finishes (`100%`), **remove `IO0 → GND`** (and `DevKit EN → GND`), restore `U0T → D16`, `U0R → D17`, press **RST** on ESP32-CAM.

### Board B: ESP32 DevKit V1 (`Sketches/_esp32_controller/_esp32_controller.ino`)
> Keep **`RX0` / `TX0`** empty (`U0T`/`U0R` stay on `D16`/`D17`).
- **Board:** `DOIT ESP32 DEVKIT V1` *(or `ESP32 Dev Module` with **`PSRAM: Disabled`** & `Default 4MB with spiffs`)*
- **Upload Speed:** `115200` or `921600`

---

## 6. Daily Usage & Friends Access Guide
- **Offline Auto Segregation:** Just power ON — runs Edge AI (`~834 ms`) + Ultrasonic + Servo with zero phone/Wi-Fi needed.
- **Camera Dashboard:** Turn ON mobile hotspot SSID **`Pushkar`**, Password **`987654321`**, power ON dustbin, check ESP32 IP in phone's Connected Devices (or Serial `115200`), and open `http://<IP>` in any browser.
- **Serial Calibration (`115200` on DevKit USB):** `R` (test Blue), `N` (test Green), `H` (Home/Auto), `A <0-180>` (test angle), `G0`/`G1` (Ultrasonic gate OFF/ON), `S` (live telemetry).
- **Adjust Permanent Angles:** Edit `ANGLE_HOME` (`90`), `ANGLE_RECYCLABLE` (`25`), `ANGLE_NON_RECYCLABLE` (`155`) in `Sketches/_esp32_controller/_esp32_controller.ino` lines 26–28.
