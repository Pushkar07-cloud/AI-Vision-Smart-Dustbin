"""
Google Material Design 3 Telemetry & Sorting Dashboard
AI Vision Smart Waste Segregation System
Compliant with Google Modern Web Guidelines, Material 3 Design Tokens, and WCAG AA Accessibility.
"""

import sys
import os
import time
import json
import csv
from datetime import datetime
from pathlib import Path

# Add project root and src to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import cv2

# Project modules
from src.camera import CameraManager
from src.predict import WasteClassifier
from src.esp32_controller import ESP32Controller
from src.ultrasonic import UltrasonicSensor, FillLevelMonitor
from src.sorting_logic import SortingSystem

# ==============================================================================
# PAGE CONFIGURATION (Web.dev Best Practices: Viewport, Meta Title, Snappy Layout)
# ==============================================================================
st.set_page_config(
    page_title="VisionBin — Material 3 Waste Segregation",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# MATERIAL DESIGN 3 DESIGN TOKENS & RESPONSIVE STYLING
# ==============================================================================
MD3_CSS = """
<style>
    /* Google Sans / Roboto Typography Stack */
    @import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;600;700&family=Roboto:wght@300;400;500;700&family=Roboto+Mono:wght@400;500&display=swap');

    :root {
        --md-sys-color-primary: #00639b;
        --md-sys-color-on-primary: #ffffff;
        --md-sys-color-primary-container: #cce5ff;
        --md-sys-color-on-primary-container: #001d32;
        --md-sys-color-surface: #f8f9fa;
        --md-sys-color-surface-container: #ffffff;
        --md-sys-color-surface-container-high: #eceff1;
        --md-sys-color-outline: #74777f;
        --md-sys-color-outline-variant: #c4c6cf;
        --md-sys-color-error: #ba1a1a;
        --md-sys-color-error-container: #ffdad6;
        --md-sys-color-success: #1b6d2e;
        --md-sys-color-success-container: #c8e6c9;
        
        /* Category Semantic Tokens */
        --cat-plastic-bg: #e1f5fe;
        --cat-plastic-text: #01579b;
        --cat-plastic-border: #81d4fa;
        --cat-organic-bg: #e8f5e9;
        --cat-organic-text: #1b5e20;
        --cat-organic-border: #a5d6a7;
        --cat-paper-bg: #fff3e0;
        --cat-paper-text: #e65100;
        --cat-paper-border: #ffcc80;
        --cat-metal-bg: #eceff1;
        --cat-metal-text: #37474f;
        --cat-metal-border: #b0bec5;
        --cat-unknown-bg: #f5f5f5;
        --cat-unknown-text: #616161;
        --cat-unknown-border: #e0e0e0;
        --cat-ewaste-bg: #ffebee;
        --cat-ewaste-text: #b71c1c;
        --cat-ewaste-border: #ef5350;
    }

    html, body, [class*="css"] {
        font-family: 'Google Sans', 'Roboto', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1f1f1f;
        background-color: var(--md-sys-color-surface);
    }

    /* Top App Bar Header */
    .md3-app-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 16px 24px;
        background: #ffffff;
        border-bottom: 1px solid var(--md-sys-color-outline-variant);
        border-radius: 16px;
        margin-bottom: 24px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .md3-app-bar h1 {
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0;
        color: var(--md-sys-color-primary);
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .md3-app-bar p {
        margin: 0;
        font-size: 0.875rem;
        color: #5f6368;
    }

    /* Surface Card with Tonal Elevation */
    .md3-card {
        background: #ffffff;
        border: 1px solid var(--md-sys-color-outline-variant);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 16px;
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .md3-card:hover {
        border-color: #90caf9;
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    }
    .md3-card-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #202124;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Metric Card */
    .md3-metric-tile {
        background: #ffffff;
        border: 1px solid #e0e2ec;
        border-radius: 12px;
        padding: 16px;
        text-align: left;
    }
    .md3-metric-tile .label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #5f6368;
        margin-bottom: 4px;
    }
    .md3-metric-tile .value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1a73e8;
        font-family: 'Google Sans', sans-serif;
    }

    /* Material Status Badges / Chips */
    .md3-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        line-height: 1.4;
    }
    .md3-badge-online {
        background: var(--md-sys-color-success-container);
        color: var(--md-sys-color-success);
        border: 1px solid #a5d6a7;
    }
    .md3-badge-offline {
        background: var(--md-sys-color-error-container);
        color: var(--md-sys-color-error);
        border: 1px solid #ef9a9a;
    }
    .md3-badge-sim {
        background: #e3f2fd;
        color: #0d47a1;
        border: 1px solid #90caf9;
    }

    /* Classification Hero Result */
    .md3-hero-prediction {
        border-radius: 14px;
        padding: 20px;
        text-align: center;
        margin: 12px 0;
        border: 2px solid;
    }
    .md3-hero-prediction.PLASTIC {
        background: var(--cat-plastic-bg);
        border-color: var(--cat-plastic-border);
        color: var(--cat-plastic-text);
    }
    .md3-hero-prediction.ORGANIC {
        background: var(--cat-organic-bg);
        border-color: var(--cat-organic-border);
        color: var(--cat-organic-text);
    }
    .md3-hero-prediction.PAPER {
        background: var(--cat-paper-bg);
        border-color: var(--cat-paper-border);
        color: var(--cat-paper-text);
    }
    .md3-hero-prediction.METAL {
        background: var(--cat-metal-bg);
        border-color: var(--cat-metal-border);
        color: var(--cat-metal-text);
    }
    .md3-hero-prediction.UNKNOWN {
        background: var(--cat-unknown-bg);
        border-color: var(--cat-unknown-border);
        color: var(--cat-unknown-text);
    }
    .md3-hero-prediction.E-WASTE {
        background: var(--cat-ewaste-bg);
        border-color: var(--cat-ewaste-border);
        color: var(--cat-ewaste-text);
    }

    /* Buttons Styling */
    div.stButton > button {
        border-radius: 24px;
        font-weight: 500;
        font-family: 'Google Sans', sans-serif;
        padding: 8px 20px;
        border: 1px solid var(--md-sys-color-outline-variant);
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        border-color: var(--md-sys-color-primary);
        color: var(--md-sys-color-primary);
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
    }
</style>
"""
st.markdown(MD3_CSS, unsafe_allow_html=True)

# ==============================================================================
# STATE & SYSTEM INITIALIZATION
# ==============================================================================
CONFIG_PATH = str(PROJECT_ROOT / "config" / "settings.json")
HISTORY_FILE = str(PROJECT_ROOT / "data" / "classification_history.csv")

def load_config() -> dict:
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    return {}

def save_config(cfg: dict):
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=4)

if "sorting_system" not in st.session_state:
    st.session_state.sorting_system = SortingSystem(CONFIG_PATH)
    st.session_state.sorting_system.initialize()

system: SortingSystem = st.session_state.sorting_system

if "last_classified_result" not in st.session_state:
    st.session_state.last_classified_result = None

# ==============================================================================
# TOP APP BAR (Semantic Header & System Health Pills)
# ==============================================================================
sys_status = system.get_system_status()
is_sim = sys_status.get("simulation_mode", False)
cam_connected = system.camera.is_connected()
esp_connected = system.esp32.is_connected()
model_loaded = system.classifier.is_loaded()

cam_pill = (
    '<span class="md3-badge md3-badge-online">● Camera Ready</span>' if cam_connected
    else '<span class="md3-badge md3-badge-offline">○ Camera Offline</span>'
)
esp_pill = (
    '<span class="md3-badge md3-badge-online">● ESP32 Ready</span>' if esp_connected
    else '<span class="md3-badge md3-badge-offline">○ ESP32 Disconnected</span>'
)
model_pill = (
    '<span class="md3-badge md3-badge-online">● Model Active</span>' if model_loaded
    else '<span class="md3-badge md3-badge-offline">○ Model Unloaded</span>'
)
env_pill = (
    '<span class="md3-badge md3-badge-sim">⚡ Simulation Mode</span>' if is_sim
    else '<span class="md3-badge md3-badge-online">🔌 Physical HW</span>'
)

st.markdown(f"""
<header class="md3-app-bar">
    <div>
        <h1>♻️ AI Vision Smart Dustbin</h1>
        <p>Autonomous 4-Stream Waste Segregation • Edge ML Inference (MobileNetV2 MPS) • ESP32 Actuation</p>
    </div>
    <div style="display: flex; gap: 8px; flex-wrap: wrap;">
        {env_pill}
        {model_pill}
        {cam_pill}
        {esp_pill}
    </div>
</header>
""", unsafe_allow_html=True)

# ==============================================================================
# SIDEBAR CONTROLS (Quick Access Hardware & Calibration Actions)
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎛️ System Operations")
    
    col_init1, col_init2 = st.columns(2)
    with col_init1:
        if st.button("🚀 Init System", use_container_width=True):
            with st.spinner("Connecting peripherals..."):
                status = system.initialize()
                st.rerun()
    with col_init2:
        if st.button("🔄 Shutdown", use_container_width=True):
            system.shutdown()
            st.rerun()

    st.markdown("---")
    st.markdown("### 📷 Camera Controller")
    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.button("▶️ Connect Cam", use_container_width=True):
            system.camera.connect()
            st.rerun()
    with c_btn2:
        if st.button("⏹️ Disconnect", use_container_width=True):
            system.camera.disconnect()
            st.rerun()

    st.markdown("---")
    st.markdown("### 🤖 Servo Fast Test")
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        if st.button("🔵 PLASTIC (20°)", use_container_width=True):
            resp = system.esp32.send_command("PLASTIC")
            st.toast(f"ESP32: {resp}")
        if st.button("🟠 PAPER (120°)", use_container_width=True):
            resp = system.esp32.send_command("PAPER")
            st.toast(f"ESP32: {resp}")
    with s_col2:
        if st.button("🟢 ORGANIC (70°)", use_container_width=True):
            resp = system.esp32.send_command("ORGANIC")
            st.toast(f"ESP32: {resp}")
        if st.button("⚪ METAL (170°)", use_container_width=True):
            resp = system.esp32.send_command("METAL")
            st.toast(f"ESP32: {resp}")

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        if st.button("🏠 Home Position", use_container_width=True):
            system.reset_home()
            st.toast("Servo Centered (90°)")
    with col_h2:
        if st.button("🛑 EMERGENCY", use_container_width=True, type="primary"):
            system.emergency_stop()
            st.toast("EMERGENCY STOP ACTIVATED!")

# ==============================================================================
# MAIN TABS ARCHITECTURE (Material 3 Tabs Navigation)
# ==============================================================================
tab_live, tab_analytics, tab_diagnostics, tab_settings = st.tabs([
    "📸 Live Vision & Sorting",
    "📊 Analytics & Telemetry",
    "🛠️ Hardware Calibration",
    "⚙️ Configuration"
])

# ------------------------------------------------------------------------------
# TAB 1: LIVE VISION & SORTING
# ------------------------------------------------------------------------------
with tab_live:
    col_vision, col_decision = st.columns([1.3, 1], gap="medium")
    
    with col_vision:
        st.markdown('<div class="md3-card">', unsafe_allow_html=True)
        st.markdown('<div class="md3-card-header">📹 Optical Sensor Feed (Android IP Stream)</div>', unsafe_allow_html=True)
        
        cfg = load_config()
        cam_cfg = cfg.get("camera", {})
        saved_cam_ip = cam_cfg.get("ip_address", "172.22.172.91")
        saved_cam_port = cam_cfg.get("port", 8080)
        
        # Inline IP Quick Tools
        q_c1, q_c2, q_c3 = st.columns([2.2, 1.1, 1.3])
        with q_c1:
            input_cam_ip = st.text_input("Camera IP", value=saved_cam_ip, label_visibility="collapsed", placeholder="e.g. 172.22.172.91")
        with q_c2:
            if st.button("💾 Apply IP", use_container_width=True):
                cfg["camera"]["ip_address"] = input_cam_ip
                save_config(cfg)
                system.camera.ip = input_cam_ip
                system.camera.stream_url = f"http://{input_cam_ip}:{saved_cam_port}/video"
                system.camera.snapshot_url = f"http://{input_cam_ip}:{saved_cam_port}/shot.jpg"
                system.camera.connect()
                st.toast(f"Camera IP set to {input_cam_ip}")
                st.rerun()
        with q_c3:
            if st.button("🔍 Auto-Detect", use_container_width=True, help="Scan Wi-Fi subnet for phone camera and ESP32"):
                from src.network_discovery import scan_devices_on_subnet
                with st.spinner("Scanning Wi-Fi..."):
                    d_cam, d_esp = scan_devices_on_subnet()
                    msg = []
                    if d_cam:
                        cfg["camera"]["ip_address"] = d_cam
                        system.camera.ip = d_cam
                        system.camera.stream_url = f"http://{d_cam}:{saved_cam_port}/video"
                        system.camera.snapshot_url = f"http://{d_cam}:{saved_cam_port}/shot.jpg"
                        system.camera.connect()
                        msg.append(f"Cam: {d_cam}")
                    if d_esp:
                        cfg["esp32"]["wifi_ip"] = d_esp
                        cfg["esp32"]["connection_type"] = "wifi"
                        cfg["system"]["simulation_mode"] = False
                        system.esp32.wifi_ip = d_esp
                        system.esp32.connection_type = "wifi"
                        system.esp32.simulation_mode = False
                        system.esp32.connect()
                        msg.append(f"ESP32: {d_esp}")
                    save_config(cfg)
                    st.toast("Discovered: " + (", ".join(msg) if msg else "None found"))
                    st.rerun()

        stream_url = f"http://{input_cam_ip}:{saved_cam_port}/video"
        
        # Detect if running on Render Cloud or Local
        is_cloud_env = bool(os.getenv("RENDER") or os.getenv("DYNO"))
        default_mode_index = 1 if is_cloud_env else 0
        cam_mode = st.radio("Camera Source", ["📱 Live IP Webcam Stream", "📷 Browser Direct Camera"], index=default_mode_index, horizontal=True)

        if is_cloud_env:
            st.info("☁️ **Running on Render Cloud:** Use **📷 Browser Direct Camera** to snap pictures directly using your phone or laptop camera for instant zero-lag classification!")

        if cam_mode == "📱 Live IP Webcam Stream":
            col_hint1, col_hint2, col_hint3 = st.columns([1.3, 1.2, 1.3])
            with col_hint1:
                run_live = st.toggle("🔴 Stream Live Video", value=False, help="Continuous real-time video stream via Streamlit WebSocket")
            with col_hint2:
                btn_grab = st.button("📸 Grab Single Frame", use_container_width=True)
            with col_hint3:
                st.markdown(f'<a href="http://{input_cam_ip}:{saved_cam_port}/" target="_blank" style="display: block; text-align: center; padding: 7px; font-size: 0.85rem; text-decoration: none; font-weight: 500; border: 1px solid #ccc; border-radius: 20px;">🌐 Open Phone Panel</a>', unsafe_allow_html=True)

            feed_placeholder = st.empty()

            if run_live:
                # Direct Streamlit WebSocket live stream (works in Safari, Chrome, and phones with ZERO CORS/PNA issues)
                st.caption("🔴 Live Stream Active. Toggle OFF to freeze.")
                stream_count = 0
                while run_live and stream_count < 120:  # Stream for up to ~15 seconds per turn to keep UI responsive
                    frame = system.camera.capture_frame()
                    if frame is not None:
                        feed_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="● LIVE CAMERA FEED", use_container_width=True)
                    time.sleep(0.08)
                    stream_count += 1
            elif btn_grab or ("cached_preview" in st.session_state and st.session_state["cached_preview"] is not None):
                if btn_grab:
                    preview_frame = system.camera.capture_frame()
                    if preview_frame is not None:
                        st.session_state["cached_preview"] = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
                if st.session_state.get("cached_preview") is not None:
                    feed_placeholder.image(st.session_state["cached_preview"], caption="Camera Frame Snapshot", use_container_width=True)
            else:
                # Default view: grab initial frame directly
                preview_frame = system.camera.capture_frame()
                if preview_frame is not None:
                    st.session_state["cached_preview"] = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
                    feed_placeholder.image(st.session_state["cached_preview"], caption="Camera Ready (Toggle '🔴 Stream Live Video' for real-time motion)", use_container_width=True)
                else:
                    if is_cloud_env:
                        feed_placeholder.warning(f"☁️ Cloud Mode: Render cannot reach local private IP {input_cam_ip}:{saved_cam_port}. Switch to '📷 Browser Direct Camera' above or run locally on your Mac (http://localhost:8501) for the live physical dustbin stream.")
                    else:
                        feed_placeholder.info(f"Connecting to phone camera at {input_cam_ip}:{saved_cam_port}...")

            st.markdown("---")
            # Action button with ultra-fast instant evaluation (Local IP Camera)
            btn_col1, btn_col2 = st.columns([1.8, 1.2])
            with btn_col1:
                btn_capture = st.button("⚡ Instant Capture & Sort Waste Item", type="primary", use_container_width=True)
            with btn_col2:
                auto_eval = st.toggle("🔄 Continuous Auto (1s)", value=False, help="Continuously classify waste every second")

            if btn_capture or auto_eval:
                t_total_0 = time.time()
                if not system.classifier.is_loaded():
                    system.classifier.load_model()
                
                # Fast snapshot grab
                t_cam_0 = time.time()
                img_rgb = system.camera.capture_for_classification(force=True)
                t_cam = (time.time() - t_cam_0) * 1000
                
                if img_rgb is not None:
                    # Fast inference: takes only 11ms on M4!
                    t_inf_0 = time.time()
                    result = system.classifier.predict(img_rgb)
                    t_inf = (time.time() - t_inf_0) * 1000
                    total_latency = (time.time() - t_total_0) * 1000
                    
                    result["latency_cam_ms"] = round(t_cam, 1)
                    result["latency_infer_ms"] = round(t_inf, 1)
                    result["latency_total_ms"] = round(total_latency, 1)
                    st.session_state.last_classified_result = result
                    
                    # Execute sorting asynchronously (non-blocking)
                    if result["status"] == "ACCEPTED":
                        cat = result["category"]
                        system.category_counts[cat] = system.category_counts.get(cat, 0) + 1
                        system.total_items += 1
                        if system.esp32.is_connected():
                            system.esp32.sort_waste(cat)
                            system._record_event(result, "OK")
                        else:
                            system._record_event(result, "ESP32_DISCONNECTED")
                    else:
                        system.category_counts["UNKNOWN"] = system.category_counts.get("UNKNOWN", 0) + 1
                        system.total_items += 1
                        system._record_event(result, "REJECTED_UNKNOWN")
                    
                    if auto_eval:
                        time.sleep(1.0)
                    st.rerun()
                else:
                    if is_cloud_env:
                        st.error(f"Cannot connect to private LAN IP {input_cam_ip} from cloud Render. Switch to '📷 Browser Direct Camera'!")
                    else:
                        st.warning(f"Could not connect to {input_cam_ip}:{saved_cam_port}. Ensure 'Start server' is running in IP Webcam.")
        else:
            # Browser Direct Camera / File Upload Mode (Zero-lag Cloud & Remote Friendly)
            st.caption("📸 Take a photo directly with your device camera or upload a file:")
            browser_img = st.camera_input("Snap picture of waste item")
            uploaded_file = st.file_uploader("Or select waste image from file", type=["jpg", "jpeg", "png"])
            
            selected_source = browser_img or uploaded_file
            if selected_source is not None:
                from PIL import Image
                pil_img = Image.open(selected_source).convert("RGB")
                img_np = np.array(pil_img)
                
                # Instant classification
                t0 = time.time()
                result = system.classifier.predict(img_np)
                t_inf = (time.time() - t0) * 1000
                result["latency_cam_ms"] = 0.0
                result["latency_infer_ms"] = round(t_inf, 1)
                result["latency_total_ms"] = round(t_inf, 1)
                st.session_state.last_classified_result = result
                cat = result["category"]
                if result["status"] == "ACCEPTED":
                    system.category_counts[cat] = system.category_counts.get(cat, 0) + 1
                    system.total_items += 1
                    if system.esp32.is_connected():
                        system.esp32.sort_waste(cat)
                        system._record_event(result, "OK")
                else:
                    system.category_counts["UNKNOWN"] = system.category_counts.get("UNKNOWN", 0) + 1
                    system.total_items += 1
                    system._record_event(result, "REJECTED_UNKNOWN")

        st.markdown('</div>', unsafe_allow_html=True)

    with col_decision:
        st.markdown('<div class="md3-card">', unsafe_allow_html=True)
        st.markdown('<div class="md3-card-header">🎯 Real-Time Classification Output</div>', unsafe_allow_html=True)
        
        res = st.session_state.last_classified_result
        if res:
            cat = res["category"]
            conf = res["confidence"]
            status = res["status"]
            thresh = res.get("threshold", 0.70)
            lat_tot = res.get("latency_total_ms")
            lat_cam = res.get("latency_cam_ms")
            lat_inf = res.get("latency_infer_ms")
            
            speed_badge = ""
            if lat_tot is not None and isinstance(lat_tot, (int, float)):
                cam_txt = f" • 📷 Cam: {lat_cam:.0f}ms" if (lat_cam is not None and isinstance(lat_cam, (int, float))) else ""
                inf_txt = f" • 🧠 M4 MPS: {lat_inf:.0f}ms" if (lat_inf is not None and isinstance(lat_inf, (int, float))) else ""
                speed_badge = f"""
                <div style="margin-top: 8px; font-size: 0.8rem; color: #202124; background: #e8f0fe; border-radius: 8px; padding: 4px 8px; display: inline-block;">
                    ⚡ <strong>{lat_tot:.0f}ms Total</strong>{cam_txt}{inf_txt}
                </div>
                """
            
            # Hero Prediction Card
            icon_map = {
                "PLASTIC": "🥤",
                "ORGANIC": "🍌",
                "PAPER": "📄",
                "METAL": "🥫",
                "E-WASTE": "🚫",
                "UNKNOWN": "❓"
            }
            cat_icon = icon_map.get(cat, "📦")
            
            if cat == "E-WASTE":
                badge_markup = '<span class="md3-badge md3-badge-offline">✕ Blocked: Hazardous E-Waste</span>'
                status_subtitle = res.get("reason", "Electronic waste cannot be sorted into domestic bins.")
            elif status == "ACCEPTED":
                badge_markup = '<span class="md3-badge md3-badge-online">✓ Actuation Triggered</span>'
                status_subtitle = f"Confidence: <strong>{conf:.1%}</strong> • Threshold: <strong>{thresh:.0%}</strong>"
            else:
                badge_markup = '<span class="md3-badge md3-badge-offline">✕ Rejected to Unknown Bin</span>'
                status_subtitle = f"Confidence: <strong>{conf:.1%}</strong> • Threshold: <strong>{thresh:.0%}</strong>"

            st.markdown(f"""
            <div class="md3-hero-prediction {cat}">
                <div style="font-size: 2.2rem; margin-bottom: 4px;">{cat_icon}</div>
                <div style="font-size: 1.6rem; font-weight: 700; letter-spacing: 0.5px;">{cat}</div>
                <div style="font-size: 0.95rem; margin-top: 4px; font-weight: 500;">
                    {status_subtitle}
                </div>
                <div style="margin-top: 8px;">
                    {badge_markup}
                </div>
                {speed_badge}
            </div>
            """, unsafe_allow_html=True)
            
            # Softmax Probability Distribution Bar
            all_scores = res.get("all_scores", {})
            if all_scores:
                st.markdown("##### Class Probability Distribution")
                score_items = [
                    {"Category": k.upper(), "Probability": v} 
                    for k, v in all_scores.items()
                ]
                df_scores = pd.DataFrame(score_items)
                
                fig = px.bar(
                    df_scores, 
                    x="Probability", 
                    y="Category", 
                    orientation='h',
                    range_x=[0, 1.0],
                    text_auto='.1%',
                    color="Category",
                    color_discrete_map={
                        "PLASTIC": "#0288d1",
                        "ORGANIC": "#2e7d32",
                        "PAPER": "#f57c00",
                        "METAL": "#546e7a"
                    }
                )
                fig.add_vline(x=thresh, line_dash="dash", line_color="#d32f2f", annotation_text="Gate (70%)")
                fig.update_layout(
                    height=200, 
                    margin=dict(l=10, r=10, t=10, b=10),
                    showlegend=False,
                    xaxis_title=None,
                    yaxis_title=None,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No inference triggered yet. Present an object to camera and click 'Capture & Sort Waste Item'.")

        st.markdown('</div>', unsafe_allow_html=True)
        
        # Proximity Sensor & Actuator Health Card
        st.markdown('<div class="md3-card">', unsafe_allow_html=True)
        st.markdown('<div class="md3-card-header">📡 Edge Sensor Telemetry</div>', unsafe_allow_html=True)
        
        u_status = system.ultrasonic.get_status()
        e_status = system.esp32.get_status()
        
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            raw_dist = u_status.get('distance_cm')
            if raw_dist is not None and isinstance(raw_dist, (int, float)):
                dist_str = f"{float(raw_dist):.1f} <span style='font-size: 1rem;'>cm</span>"
            else:
                dist_str = "<span style='font-size: 1.2rem; color: #1b6d2e;'>Standby</span>"
            st.markdown(f"""
            <div class="md3-metric-tile">
                <div class="label">Ultrasonic Sensor</div>
                <div class="value">{dist_str}</div>
            </div>
            """, unsafe_allow_html=True)
        with col_m2:
            st.markdown(f"""
            <div class="md3-metric-tile">
                <div class="label">Chute Current Pos</div>
                <div class="value">{e_status.get('current_position', 'HOME')}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 2: ANALYTICS & TELEMETRY
# ------------------------------------------------------------------------------
with tab_analytics:
    st.markdown('<div class="md3-card">', unsafe_allow_html=True)
    st.markdown('<div class="md3-card-header">📊 Segregation KPIs & Fill Levels</div>', unsafe_allow_html=True)
    
    counts = system.category_counts
    total = system.total_items
    
    kpi_cols = st.columns(5)
    with kpi_cols[0]:
        st.metric("Total Classified", total)
    with kpi_cols[1]:
        st.metric("Plastic", counts.get("PLASTIC", 0))
    with kpi_cols[2]:
        st.metric("Organic", counts.get("ORGANIC", 0))
    with kpi_cols[3]:
        st.metric("Paper", counts.get("PAPER", 0))
    with kpi_cols[4]:
        st.metric("Metal", counts.get("METAL", 0))
        
    st.markdown("---")
    
    col_chart1, col_chart2 = st.columns([1, 1], gap="medium")
    with col_chart1:
        st.markdown("##### Category Volume Proportion")
        active_counts = {k: v for k, v in counts.items() if k != "UNKNOWN" and v > 0}
        if active_counts:
            df_pie = pd.DataFrame(list(active_counts.items()), columns=["Category", "Count"])
            fig_pie = px.pie(
                df_pie, 
                names="Category", 
                values="Count", 
                hole=0.45,
                color="Category",
                color_discrete_map={
                    "PLASTIC": "#0288d1",
                    "ORGANIC": "#2e7d32",
                    "PAPER": "#f57c00",
                    "METAL": "#546e7a"
                }
            )
            fig_pie.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=280)
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No sorted items recorded in this session.")

    with col_chart2:
        st.markdown("##### Compartment Capacity Estimator")
        fill_levels = system.fill_monitor.get_all_fill_levels()
        for cat_name, fill_pct in fill_levels.items():
            st.write(f"**{cat_name}** ({fill_pct:.0f}% capacity)")
            st.progress(min(fill_pct / 100.0, 1.0))
            
    st.markdown('</div>', unsafe_allow_html=True)
    
    # History Log Table
    st.markdown('<div class="md3-card">', unsafe_allow_html=True)
    st.markdown('<div class="md3-card-header">📜 Audit Trail & Historical Classification Log</div>', unsafe_allow_html=True)
    
    history_records = system.get_history(limit=100)
    if history_records:
        df_hist = pd.DataFrame(history_records)
        st.dataframe(df_hist.tail(25).iloc[::-1], use_container_width=True, height=260)
        
        csv_data = df_hist.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Audit History (CSV)",
            data=csv_data,
            file_name=f"waste_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.info("Historical log is currently empty.")
    st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 3: HARDWARE CALIBRATION & DIAGNOSTICS
# ------------------------------------------------------------------------------
with tab_diagnostics:
    st.markdown('<div class="md3-card">', unsafe_allow_html=True)
    st.markdown('<div class="md3-card-header">🔧 Servo Angle Calibration & Hardware Verification</div>', unsafe_allow_html=True)
    st.markdown("Adjust individual quadrant chute target angles to align precisely with your physical 4-compartment container.")

    cfg = load_config()
    current_angles = cfg.get("esp32", {}).get("servo_positions", {
        "PLASTIC": 20, "ORGANIC": 70, "PAPER": 120, "METAL": 170, "HOME": 90
    })

    cal_col1, cal_col2 = st.columns(2)
    with cal_col1:
        p_angle = st.slider("Plastic Target Angle (°)", 0, 180, current_angles.get("PLASTIC", 20))
        o_angle = st.slider("Organic Target Angle (°)", 0, 180, current_angles.get("ORGANIC", 70))
        h_angle = st.slider("Home / Neutral Angle (°)", 0, 180, current_angles.get("HOME", 90))
    with cal_col2:
        pa_angle = st.slider("Paper Target Angle (°)", 0, 180, current_angles.get("PAPER", 120))
        m_angle = st.slider("Metal Target Angle (°)", 0, 180, current_angles.get("METAL", 170))
        
        if st.button("💾 Commit Angles to Firmware Config", use_container_width=True):
            cfg["esp32"]["servo_positions"] = {
                "PLASTIC": p_angle,
                "ORGANIC": o_angle,
                "PAPER": pa_angle,
                "METAL": m_angle,
                "HOME": h_angle
            }
            save_config(cfg)
            system.esp32.servo_positions = cfg["esp32"]["servo_positions"]
            st.success("Calibration profile updated in settings.json!")

    st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 4: CONFIGURATION
# ------------------------------------------------------------------------------
with tab_settings:
    st.markdown('<div class="md3-card">', unsafe_allow_html=True)
    st.markdown('<div class="md3-card-header">⚙️ System & Network Configuration</div>', unsafe_allow_html=True)

    cfg = load_config()
    
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("##### 📷 Camera Settings")
        cam_ip = st.text_input("Android Phone IP Address", cfg.get("camera", {}).get("ip_address", "172.22.172.91"))
        cam_port = st.number_input("IP Webcam Port", value=int(cfg.get("camera", {}).get("port", 8080)), min_value=1, max_value=65535)
        thresh_val = st.slider("Classification Gate Threshold", 0.50, 0.95, float(cfg.get("model", {}).get("confidence_threshold", 0.70)), step=0.05)
    
    with col_c2:
        st.markdown("##### 🤖 ESP32 Actuator Settings")
        conn_mode = st.radio("ESP32 Connection Interface", ["wifi", "serial"], index=0 if cfg.get("esp32", {}).get("connection_type", "wifi") == "wifi" else 1, horizontal=True)
        if conn_mode == "wifi":
            esp_wifi_ip = st.text_input("ESP32 Wi-Fi IP Address", cfg.get("esp32", {}).get("wifi_ip", "172.22.172.6"))
            esp_wifi_port = st.number_input("ESP32 Wi-Fi HTTP Port", value=int(cfg.get("esp32", {}).get("wifi_port", 80)), min_value=1, max_value=65535)
            esp_port = cfg.get("esp32", {}).get("port", "/dev/cu.usbserial-0001")
            baud = cfg.get("esp32", {}).get("baud_rate", 115200)
        else:
            esp_port = st.text_input("ESP32 USB Serial Port", cfg.get("esp32", {}).get("port", "/dev/cu.usbserial-0001"))
            baud = st.selectbox("Baud Rate", [115200, 9600, 57600], index=0)
            esp_wifi_ip = cfg.get("esp32", {}).get("wifi_ip", "172.22.172.6")
            esp_wifi_port = cfg.get("esp32", {}).get("wifi_port", 80)
        
        sim_val = st.toggle("Enable Simulation Mode (No Hardware Required)", value=cfg.get("system", {}).get("simulation_mode", False))

    if st.button("Apply & Save All Parameters", type="primary"):
        cfg["camera"]["ip_address"] = cam_ip
        cfg["camera"]["port"] = cam_port
        cfg["model"]["confidence_threshold"] = thresh_val
        cfg["esp32"]["connection_type"] = conn_mode
        cfg["esp32"]["wifi_ip"] = esp_wifi_ip
        cfg["esp32"]["wifi_port"] = esp_wifi_port
        cfg["esp32"]["port"] = esp_port
        cfg["esp32"]["baud_rate"] = baud
        cfg["system"]["simulation_mode"] = sim_val
        save_config(cfg)
        
        # Apply to live system
        system.camera.ip = cam_ip
        system.camera.port = cam_port
        system.camera.stream_url = f"http://{cam_ip}:{cam_port}/video"
        system.camera.snapshot_url = f"http://{cam_ip}:{cam_port}/shot.jpg"
        system.esp32.connection_type = conn_mode
        system.esp32.wifi_ip = esp_wifi_ip
        system.esp32.wifi_port = esp_wifi_port
        system.esp32.simulation_mode = sim_val
        system.classifier.confidence_threshold = thresh_val
        system.initialize()
        
        st.success("All configuration changes saved and live system re-initialized!")
        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("""
<div style="text-align: center; color: #74777f; font-size: 0.8rem; margin-top: 32px; padding: 16px;">
    VisionBin • BTech Robotics & AI Capstone • Material Design 3 • Local Apple Silicon MPS Inference
</div>
""", unsafe_allow_html=True)
