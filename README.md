---
title: AI Vision Smart Dustbin
emoji: ♻️
colorFrom: blue
colorTo: green
sdk: streamlit
app_file: app.py
pinned: false
---

# 🗑️ AI Smart Waste Segregation Dustbin

An intelligent waste segregation system that uses **computer vision and machine learning** to automatically classify and sort waste into four categories: **Plastic**, **Organic**, **Paper**, and **Metal**.

Built as a BTech Robotics & Artificial Intelligence project.

---

## ⚡ Latest Production Build — Standalone Edge AI (ESP32-CAM + DevKit V1)

The newest production hardware setup runs **on-device Edge Impulse inference directly on an AI-Thinker ESP32-CAM (`GC2145`)** paired with an **ESP32 DevKit V1**, **HC-SR04 ultrasonic sensor**, and **MG996R servo** (no laptop or cloud required for sorting):

- **Start Here (Visual Wiring & Setup):** [`OPEN_ME_START_HERE.html`](./OPEN_ME_START_HERE.html) · [`SETUP_AND_WIRING_GUIDE.md`](./SETUP_AND_WIRING_GUIDE.md) · [`README_FIRST.txt`](./README_FIRST.txt)
- **ESP32-CAM Firmware:** [`Sketches/_final/_final.ino`](./Sketches/_final/_final.ino) *(on-device classification + live web preview)*
- **Main Controller Firmware:** [`Sketches/_esp32_controller/_esp32_controller.ino`](./Sketches/_esp32_controller/_esp32_controller.ino) *(calibrated angles: Home `100°` / Recyclable `60°` / Non-Recyclable `140°`, `15 cm` trigger with `1 s` settle delay)*
- **Servo Calibration Utility:** [`Sketches/_servo_calibrator/_servo_calibrator.ino`](./Sketches/_servo_calibrator/_servo_calibrator.ino)
- **Arduino Inference Library:** [`Libraries/final_project_inferencing/`](./Libraries/final_project_inferencing/)

*(Everything below documents the companion Python / PyTorch MobileNetV2 + Streamlit/FastAPI web dashboard version.)*

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Hardware Requirements](#hardware-requirements)
- [Software Requirements](#software-requirements)
- [Quick Start Guide](#quick-start-guide)
- [Dataset & ML Training](#dataset--ml-training)
- [Camera Setup (Android Phone)](#camera-setup-android-phone)
- [ESP32 Setup & Wiring](#esp32-setup--wiring)
- [Servo Calibration](#servo-calibration)
- [Dashboard](#dashboard)
- [Mechanical Assembly](#mechanical-assembly)
- [Troubleshooting](#troubleshooting)
- [Known Limitations](#known-limitations)
- [Project Structure](#project-structure)

---

## 🎯 Project Overview

### How It Works

1. **Object Detection** — The ultrasonic sensor detects when waste is placed at the input.
2. **Image Capture** — An Android phone camera captures an image of the waste item.
3. **AI Classification** — A MobileNetV2 neural network classifies the waste into one of 4 categories.
4. **Confidence Check** — If confidence is ≥ 70%, the system proceeds; otherwise it rejects.
5. **Servo Control** — The ESP32 rotates a servo to position a chute toward the correct compartment.
6. **Waste Sorting** — The item slides into the right compartment.
7. **Logging** — Every classification is recorded with timestamp, category, and confidence.

### ML Concepts (Beginner-Friendly)

- **Transfer Learning**: Instead of training a neural network from scratch (which needs millions of images), we take a model (MobileNetV2) that was already trained on ImageNet (1.2 million images) and "fine-tune" it for our specific task. This means we only need to train the last few layers.
- **MobileNetV2**: A lightweight CNN (Convolutional Neural Network) designed to run efficiently on mobile and edge devices. Perfect for real-time classification on a laptop.
- **Confidence Score**: The model outputs a probability for each category. The highest probability is the predicted category. If this probability is below 70%, we consider the prediction unreliable and don't sort the item.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     MacBook Air M4                          │
│                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌────────────────┐    │
│  │ IP Camera │───▶│ ML Classifier │───▶│ Serial Command │    │
│  │ (Wi-Fi)   │    │ (MobileNetV2) │    │  (PySerial)    │    │
│  └──────────┘    └──────────────┘    └───────┬────────┘    │
│                                               │             │
│  ┌──────────────────────────────────┐         │             │
│  │ Streamlit Dashboard              │         │             │
│  │ • Live feed  • Statistics        │         │             │
│  │ • Controls   • History           │         │             │
│  └──────────────────────────────────┘         │             │
└───────────────────────────────────────────────┼─────────────┘
                                                │ USB Serial
                                                ▼
┌─────────────────────────────────────────────────────────────┐
│                        ESP32                                │
│                                                             │
│  ┌────────────┐         ┌──────────────┐                   │
│  │ HC-SR04    │         │ Servo Motor   │                   │
│  │ Ultrasonic │         │ (Chute)       │                   │
│  └────────────┘         └──────────────┘                   │
│                                                             │
│         ┌──────┬──────┬──────┬──────┐                      │
│         │Plastic│Organic│Paper │Metal │                     │
│         │  Bin  │  Bin  │ Bin  │ Bin  │                     │
│         └──────┴──────┴──────┴──────┘                      │
└─────────────────────────────────────────────────────────────┘

Android Phone ──── Wi-Fi ──── MacBook ──── USB ──── ESP32
(IP Webcam)                   (Python)              (Servo + Sensor)
```

---

## 🔧 Hardware Requirements

| Component | Purpose | Notes |
|-----------|---------|-------|
| MacBook Air M4 (16GB) | Main computer, runs ML model | Required |
| Android smartphone | Camera (via IP Webcam app) | Any working camera phone |
| ESP32 dev board | Controls servo & reads sensor | Primary controller |
| Servo motor | Rotates sorting chute | SG90 or MG90S recommended |
| HC-SR04 ultrasonic sensor | Detects waste objects | 5V sensor, needs voltage divider |
| LM2596 buck converter | Powers servo motor | Set output to 5-6V with multimeter |
| Breadboard | Prototyping connections | Standard size |
| Jumper wires | Connections | Male-to-male and male-to-female |
| Dustbin body | Physical structure | Cardboard or plastic container |
| USB cable | ESP32 to MacBook | Micro-USB or USB-C depending on board |

**Budget note**: No additional purchases needed beyond what's listed. Total additional cost: ₹0 if you have all items above.

---

## 💻 Software Requirements

- Python 3.11+ (tested on 3.13)
- Arduino IDE (for ESP32 firmware upload)
- IP Webcam app (Android)
- macOS (Apple Silicon M4)

---

## 🚀 Quick Start Guide

### Step 1: Setup

```bash
# Navigate to project folder
cd "AI SMART WASTE SEGRIGATION"

# Run the setup script (creates venv, installs deps, prepares dataset)
chmod +x setup.sh
./setup.sh
```

Or manually:

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Prepare the dataset
python scripts/prepare_dataset.py
```

### Step 2: Train the ML Model

```bash
source venv/bin/activate
python src/train.py
```

Training takes approximately 5-15 minutes on an M4 MacBook. The trained model is saved to `models/waste_classifier.pth`.

### Step 3: Upload ESP32 Firmware

1. Open `esp32/smart_dustbin.ino` in Arduino IDE.
2. Install the **ESP32Servo** library (Tools → Manage Libraries → search "ESP32Servo").
3. Select your ESP32 board (Tools → Board → ESP32 Dev Module).
4. Select the correct port (Tools → Port).
5. Click Upload.

### Step 4: Setup Camera

1. Install **IP Webcam** app on your Android phone (free on Play Store).
2. Open the app → Start server.
3. Note the IP address shown (e.g., `http://192.168.1.100:8080`).
4. Edit `config/settings.json` and update `camera.ip_address` and `camera.port`.
5. Make sure phone and MacBook are on the **same Wi-Fi network**.

### Step 5: Launch Dashboard

```bash
source venv/bin/activate
./run.sh dashboard
# Or: streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

### Step 6: Test

```bash
# Test individual components
./run.sh test           # Run test suite
./run.sh test-camera    # Test camera connection
./run.sh test-esp32     # Test ESP32 connection

# Classify a single image
./run.sh predict path/to/waste_image.jpg

# Manual servo test
./run.sh test-servo
```

---

## 📊 Dataset & ML Training

### Dataset Sources

| Source | Categories Used | Images |
|--------|----------------|--------|
| [TrashNet](https://github.com/garythung/trashnet) | Plastic, Metal, Paper (+ Cardboard→Paper) | ~1,890 |
| Synthetic Generator | Organic | ~150 |

### Dataset Structure

```
dataset/
├── train/
│   ├── plastic/   (337 images)
│   ├── organic/   (105 images)
│   ├── paper/     (698 images)
│   └── metal/     (287 images)
├── validation/
│   ├── plastic/   (72 images)
│   ├── organic/   (22 images)
│   ├── paper/     (149 images)
│   └── metal/     (61 images)
└── test/
    ├── plastic/   (73 images)
    ├── organic/   (23 images)
    ├── paper/     (151 images)
    └── metal/     (62 images)
```

### Adding Your Own Images

To improve accuracy (especially for organic waste), capture photos with your phone:

```bash
# Add photos from a folder
python scripts/add_custom_images.py --category organic --source ~/photos/organic_waste

# Capture directly from phone camera
python scripts/add_custom_images.py --category organic --camera

# Then retrain
python src/train.py
```

### Training Parameters

| Parameter | Value |
|-----------|-------|
| Model | MobileNetV2 (pretrained on ImageNet) |
| Input size | 224 × 224 pixels |
| Batch size | 32 |
| Learning rate | 0.001 |
| Epochs | 15 (with early stopping) |
| Confidence threshold | 70% |
| Device | Apple Silicon MPS |

---

## 📷 Camera Setup (Android Phone)

### IP Webcam Setup

1. **Install**: Search "IP Webcam" on Google Play Store (by Pavel Khlebovich). Free version works fine.
2. **Configure**: Open app → scroll down → Set resolution to 640×480 or higher.
3. **Start**: Tap "Start server" at the bottom.
4. **Note IP**: The screen shows an IP like `http://192.168.1.100:8080`.
5. **Test**: Open that URL in a browser — you should see the live feed.

### Configuration

Edit `config/settings.json`:

```json
{
    "camera": {
        "ip_address": "192.168.1.100",   ← Your phone's IP
        "port": 8080,                     ← Port shown in IP Webcam
        "capture_interval_seconds": 2.0   ← Seconds between captures
    }
}
```

### Tips

- Keep phone plugged in (camera streaming drains battery).
- Mount phone above the waste input pointing down.
- Ensure good lighting for better classification accuracy.
- Both phone and MacBook must be on the **same Wi-Fi network**.

---

## ⚡ ESP32 Setup & Wiring

### Wiring Diagram

```
                    ┌──────────────┐
                    │    ESP32     │
                    │              │
   Servo Signal ◄───┤ GPIO 13     │
                    │              │
  HC-SR04 Trig ◄───┤ GPIO 5      │
                    │              │
  HC-SR04 Echo ────┤ GPIO 18     │◄── Through voltage divider!
  (via divider)     │              │
                    │ GND ─────────┤──── Common GND
                    │ VIN (5V) ────┤──── HC-SR04 VCC
                    └──────────────┘

   LM2596 (External Power)
   ┌───────────┐
   │ Input:    │◄── 7-12V DC adapter or battery
   │ Output:   │──── Set to 5-6V ──┬── Servo VCC (Red)
   │ GND:      │──── GND ──────────┼── Servo GND (Brown/Black)
   └───────────┘                   └── ESP32 GND (Common Ground!)
```

### ⚠️ CRITICAL: HC-SR04 Voltage Divider

The HC-SR04 Echo pin outputs **5V** but ESP32 GPIO is **3.3V** tolerant. 
You MUST use a voltage divider:

```
HC-SR04 Echo ──── 1kΩ ──┬── ESP32 GPIO 18
                        │
                       2kΩ
                        │
                       GND
```

This converts 5V → ~3.3V safely. Without this, **you can damage your ESP32!**

### Complete Wiring Table

| Component | Pin/Wire | Connects To | Notes |
|-----------|----------|-------------|-------|
| Servo Signal (Orange/Yellow) | Signal | ESP32 GPIO 13 | |
| Servo VCC (Red) | Power | LM2596 Output (+) | **NOT** ESP32 3.3V! |
| Servo GND (Brown/Black) | Ground | LM2596 Output (-) | Common GND |
| HC-SR04 VCC | Power | ESP32 VIN (5V) | |
| HC-SR04 Trig | Trigger | ESP32 GPIO 5 | |
| HC-SR04 Echo | Echo | Voltage Divider → GPIO 18 | Via 1kΩ + 2kΩ divider |
| HC-SR04 GND | Ground | ESP32 GND | Common GND |
| LM2596 GND | Ground | ESP32 GND | **Must be connected!** |

### ⚠️ Safety Checklist Before Powering On

1. ☐ Measure LM2596 output with multimeter — verify it's 5-6V
2. ☐ Confirm voltage divider is connected on HC-SR04 Echo
3. ☐ Verify all GND connections are tied together (common ground)
4. ☐ Servo is powered from LM2596, NOT from ESP32
5. ☐ Double-check all wire connections before plugging in USB

### Arduino IDE Setup

1. Open Arduino IDE.
2. Go to **File → Preferences → Additional Board Manager URLs**, add:
   ```
   https://dl.espressif.com/dl/package_esp32_index.json
   ```
3. Go to **Tools → Board → Boards Manager**, search "ESP32", install it.
4. Go to **Tools → Manage Libraries**, search "ESP32Servo", install it.
5. Select **Tools → Board → ESP32 Dev Module**.
6. Select the correct **Tools → Port** (usually `/dev/cu.usbserial-XXXX`).
7. Open `esp32/smart_dustbin.ino` and click **Upload**.

---

## 🔧 Servo Calibration

Default positions (adjust for your physical setup):

| Category | Angle | Compartment |
|----------|-------|-------------|
| PLASTIC | 20° | Front-left |
| ORGANIC | 70° | Front-right |
| PAPER | 120° | Back-right |
| METAL | 170° | Back-left |
| HOME | 90° | Center (neutral) |

### How to Calibrate

1. Launch the interactive servo test:
   ```bash
   ./run.sh test-servo
   ```
2. Send each command and observe where the servo points.
3. Adjust angles in `config/settings.json` and in the ESP32 firmware.
4. Use the ESP32 `SETPOS` command for live adjustment:
   ```
   SETPOS:0:25    # Set PLASTIC position to 25°
   SETPOS:1:75    # Set ORGANIC position to 75°
   SETPOS:2:115   # Set PAPER position to 115°
   SETPOS:3:165   # Set METAL position to 165°
   ```

---

## 📊 Dashboard

Launch the Streamlit dashboard:

```bash
./run.sh dashboard
```

Features:
- **Live camera feed** from your Android phone
- **Classification results** with confidence scores
- **System status** (camera, ESP32, model status)
- **Waste statistics** with pie charts
- **Classification history** table
- **Manual controls** (servo test, emergency stop)
- **Configuration panel** (IP, port, threshold, simulation mode)

---

## 🏗️ Mechanical Assembly

See [docs/mechanical_guide.md](docs/mechanical_guide.md) for detailed cardboard prototype instructions.

### Quick Overview

```
        TOP VIEW
    ┌──────────────────┐
    │  ┌────────────┐  │
    │  │  Input     │  │ ← Waste goes in here
    │  │  Opening   │  │
    │  │  📷 Camera │  │ ← Phone mounted above
    │  └────┬───────┘  │
    │       │ Chute    │
    │  ┌────┴───────┐  │
    │  │   Servo    │  │ ← Rotates chute
    │  └────────────┘  │
    │                  │
    │ ┌────┐  ┌────┐  │
    │ │PLST│  │ORGA│  │
    │ │    │  │    │  │
    │ └────┘  └────┘  │
    │ ┌────┐  ┌────┐  │
    │ │PAPR│  │METL│  │
    │ │    │  │    │  │
    │ └────┘  └────┘  │
    └──────────────────┘

        SIDE VIEW
    ┌──────────────────┐
    │ 📷               │ ← Phone/Camera
    │  ↓               │
    │ ━━━━ Input ━━━━  │ ← Opening
    │   \  Chute  /    │ ← Rotating chute
    │    \  ⚙️  /      │ ← Servo
    │     \   /        │
    │  ┌───┴───┐       │
    │  │ Compart│       │ ← Compartments
    │  │ ments  │       │
    │  └───────┘       │
    └──────────────────┘
```

---

## 🔍 Troubleshooting

### Camera Not Connecting

- Verify phone and MacBook are on the same Wi-Fi network.
- Check IP address and port in `config/settings.json`.
- Try opening `http://<phone-ip>:<port>/shot.jpg` in a browser.
- Restart IP Webcam app.

### ESP32 Not Responding

- Check USB cable connection.
- Verify the correct port in `config/settings.json`.
- Run `ls /dev/cu.*` to find the ESP32 port.
- Try re-uploading the firmware.
- Press the reset button on ESP32.

### Model Accuracy Is Low

- Add more real images using `scripts/add_custom_images.py`.
- Ensure good lighting when capturing training images.
- Retrain after adding images: `python src/train.py`.
- Lower the confidence threshold in settings.

### Servo Not Moving

- Check power supply (servo needs external 5-6V).
- Verify LM2596 output voltage with a multimeter.
- Ensure common GND connection.
- Test with the serial monitor in Arduino IDE.

### Dashboard Not Loading

- Ensure virtual environment is activated: `source venv/bin/activate`.
- Check if Streamlit is installed: `pip install streamlit`.
- Try: `streamlit run dashboard/app.py --server.port 8501`.

---

## ⚠️ Known Limitations

1. **Organic category uses synthetic images** — Accuracy for organic waste will be limited until real photos are added.
2. **Single sensor** — Fill-level monitoring is estimated from item counts, not actual sensor readings.
3. **Camera latency** — Wi-Fi streaming has ~0.5-1s delay.
4. **Four categories only** — Glass and other waste types are not classified.
5. **Single item processing** — System handles one item at a time.
6. **Lighting sensitivity** — Classification accuracy depends on consistent lighting.

---

## 📁 Project Structure

```
AI-SMART-DUSTBIN/
├── config/
│   └── settings.json         # All configurable parameters
├── dashboard/
│   └── app.py                # Streamlit web dashboard
├── data/
│   ├── classification_history.csv  # Sorting log
│   └── downloads/            # Raw dataset downloads
├── dataset/
│   ├── train/                # Training images
│   ├── validation/           # Validation images
│   └── test/                 # Test images
├── docs/
│   └── mechanical_guide.md   # Build instructions
├── esp32/
│   └── smart_dustbin.ino     # ESP32 Arduino firmware
├── models/
│   ├── waste_classifier.pth  # Trained ML model
│   ├── confusion_matrix.png  # Test results
│   └── training_history.png  # Training curves
├── scripts/
│   ├── prepare_dataset.py    # Dataset download & setup
│   └── add_custom_images.py  # Add your own photos
├── src/
│   ├── camera.py             # Android IP camera interface
│   ├── preprocessing.py      # Image preprocessing & augmentation
│   ├── train.py              # Model training pipeline
│   ├── predict.py            # Inference / classification
│   ├── esp32_controller.py   # Serial communication with ESP32
│   ├── ultrasonic.py         # Ultrasonic sensor handling
│   ├── sorting_logic.py      # Main sorting orchestration
│   └── main.py               # CLI entry point
├── tests/
│   └── test_all.py           # Comprehensive test suite
├── requirements.txt          # Python dependencies
├── setup.sh                  # One-time setup script
├── run.sh                    # Run script
└── README.md                 # This file
```

---

## 📝 License

This project is for educational purposes (BTech Robotics & AI).

---

*Built with ❤️ using Python, PyTorch, OpenCV, ESP32, and Streamlit*
