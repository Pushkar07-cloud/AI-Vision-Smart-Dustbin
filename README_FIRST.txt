SMART DUSTBIN AI — COMPLETE PORTABLE PACKAGE
=============================================

EASIEST WAY TO START:
--> Double-click "OPEN_ME_START_HERE.html" (opens in Chrome / Safari / Edge with full visual wiring diagram and step-by-step instructions).

FOLDER CONTENTS:
1. OPEN_ME_START_HERE.html  -> Beginner visual wiring diagram + setup wizard
2. SETUP_AND_WIRING_GUIDE.md -> Plain Markdown setup reference
3. Sketches/_final/_final.ino -> Firmware for ESP32-CAM
4. Sketches/_esp32_controller/_esp32_controller.ino -> Firmware for ESP32 DevKit V1
5. Libraries/final_project_inferencing/ -> Copy this entire folder into Documents/Arduino/libraries/

QUICK REQUIREMENTS ON A NEW LAPTOP:
- Install Arduino IDE 2.x + Silicon Labs CP210x / CH340 USB driver
- Install ESP32 Board Package v3.x (verified on 3.3.12; v2.x will NOT compile ledcAttach!)
- Copy Libraries/final_project_inferencing/ into Documents/Arduino/libraries/

USING WITHOUT A LAPTOP (FOR FRIENDS TOO):
- Plug DevKit USB into a 5V phone charger / power bank + turn ON 5V-6V servo adapter.
- Auto sorting runs automatically with zero Wi-Fi needed (~10s after boot).
- To view camera page on any phone: turn on a 2.4 GHz Hotspot (iPhone: "Maximize Compatibility") with SSID "Pushkar" (Pass "987654321"), check ESP32 IP in Connected Devices, open http://<IP> in browser.
