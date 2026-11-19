# 📋 GSD (Get Shit Done) Project Plan & Milestones

**Project:** AI Vision Smart Dustbin  
**Author:** BTech Robotics & AI Engineering Team  
**Execution Environment:** macOS (Apple Silicon M4) / Local Antigravity  
**Target Completion:** Under 48 Hours  

---

## 🎯 Executive Summary & Scope

An autonomous 4-category intelligent waste segregation dustbin integrating:
- **Computer Vision & Deep Learning**: MobileNetV2 transfer learning running locally on Apple Silicon MPS.
- **Wireless Edge Vision**: Android IP Webcam over local Wi-Fi.
- **Embedded Actuation & Sensing**: ESP32 microcontroller with PWM servo positioning (rotating chute) and HC-SR04 ultrasonic proximity detection.
- **Google Modern Web Dashboard**: Streamlit web interface adhering to **Material Design 3 (MD3)**, Core Web Vitals optimization, semantic layouts, and real-time operational telemetry.
- **Failsafe Mechanisms**: Explicit UNKNOWN/REJECT state for confidence < 70%, voltage-divider safety for 5V HC-SR04 to 3.3V ESP32 GPIO, emergency stop (ESTOP), and duplicate sorting suppression.

---

## 📊 Milestone Matrix

| Milestone | Title | Status | Verification Criteria |
| :--- | :--- | :---: | :--- |
| **M1** | Environment & Git Architecture | ✅ **DONE** | Python 3.13 venv, PyTorch MPS, OpenCV, Serial, Git initialized, .gitignore configured. |
| **M2** | Dataset Acquisition & Pipeline | ✅ **DONE** | 2,040 verified images (Plastic, Organic, Paper, Metal), zero leakage, split 70/15/15. |
| **M3** | Model Transfer Learning & Eval | 🟡 **IN PROGRESS** | MobileNetV2 fine-tuned, loss/acc curves, confusion matrix, held-out test evaluation. |
| **M4** | Android IP Camera Pipeline | ✅ **DONE** | OpenCV stream receiver, non-blocking capture, reconnection logic, local network isolation. |
| **M5** | ESP32 Firmware & Serial Protocol | ✅ **DONE** | `smart_dustbin.ino`, 115200 baud ASCII/JSON protocol, angle calibration, estop, voltage protection. |
| **M6** | Sensor & Sorting Orchestration | ✅ **DONE** | `sorting_logic.py`, HC-SR04 parser, duplicate suppression, fill-level estimation. |
| **M7** | Material Design 3 Web Dashboard | 🟡 **IN PROGRESS** | MD3 typography, responsive cards, telemetry graphs, live feed, calibration controls. |
| **M8** | Automated Testing & Code Review | ✅ **DONE** | 50 unit tests, CodeRabbit CLI installed, simulated hardware verification. |
| **M9** | Mechanical Prototype & Guide | ✅ **DONE** | Cardboard blueprint, 4-quadrant chute dimensions, electrical wiring diagram. |

---

## 🔄 Development Loop: Ralph Loop & CodeRabbit

1. **Iterative Ralph Cycle**:
   - Step A: Unit test verification (`tests/test_all.py`).
   - Step B: Failure diagnosis and targeted patch (e.g., duplicate suppression fix in `esp32_controller.py`).
   - Step C: Regression testing and commit.
   - Max 5 iterations per micro-task, max 3 review cycles per changeset.

2. **Code Review via CodeRabbit**:
   - CodeRabbit CLI installed (`/opt/homebrew/bin/coderabbit`).
   - Audit code diffs before physical deployment.
   - Zero credential leaks; local privacy preserved.

---

## 📈 Current Progress Log

- **2026-11-20 00:07**: Project structure initialized; dependencies resolved for Apple Silicon.
- **2026-11-20 00:16**: TrashNet downloaded and parsed; synthetic organic dataset bootstrapped; 2,040 total images partitioned into train/val/test.
- **2026-11-20 00:20**: ESP32 C++ firmware with PWM smoothing and safe voltage divider docs authored.
- **2026-11-20 00:29**: Git initialized; Homebrew CodeRabbit CLI (v0.9.6) installed.
- **2026-11-20 00:30**: Test suite passed with 49/50 passing (1 test skipped pending model weights). Model training initialized on Apple Silicon MPS (Epoch 1 reached 94.06% validation accuracy).
