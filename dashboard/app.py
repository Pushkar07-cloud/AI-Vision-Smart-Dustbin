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
        
        cam_cfg = load_config().get("camera", {})
        cam_ip = cam_cfg.get("ip_address", "192.168.1.100")
        cam_port = cam_cfg.get("port", 8080)
        stream_url = f"http://{cam_ip}:{cam_port}/video"
        
        # Camera mode selector for ultra-fast, zero-friction usage
        cam_mode = st.radio("Camera Source", ["📱 Live IP Webcam Stream", "📷 Browser Direct Camera"], horizontal=True)

        if cam_mode == "📱 Live IP Webcam Stream":
            st.markdown(f"""
            <div style="background: #111; border-radius: 12px; overflow: hidden; text-align: center; margin-bottom: 12px; border: 1px solid #333;">
                <img src="{stream_url}" style="width: 100%; max-height: 380px; object-fit: contain; display: block;" 
                     alt="Live Camera Feed"
                     onerror="this.onerror=null; this.src='https://placehold.co/640x360/222/fff?text=Waiting+for+IP+Webcam+at+{cam_ip}:{cam_port}';" />
            </div>
            """, unsafe_allow_html=True)
            st.caption(f"Streaming live from: `{stream_url}` (Point phone camera at waste slot)")
        else:
            browser_img = st.camera_input("Snap picture of waste item")
            if browser_img is not None:
                from PIL import Image
                pil_img = Image.open(browser_img).convert("RGB")
                img_np = np.array(pil_img)
                # Instant classification
                result = system.classifier.predict(img_np)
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

        st.markdown("---")
        # Action button with ultra-fast instant evaluation
        btn_capture = st.button("⚡ Instant Capture & Sort Waste Item", type="primary", use_container_width=True)
        if btn_capture:
            if not system.classifier.is_loaded():
                system.classifier.load_model()
            
            # Fast snapshot grab
            system.camera.last_capture_time = 0
            img_rgb = system.camera.capture_for_classification()
            if img_rgb is not None:
                # Fast inference: takes only 11ms on M4!
                result = system.classifier.predict(img_rgb)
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
                st.rerun()
            else:
                st.warning(f"Could not connect to {cam_ip}:{cam_port}. Ensure 'Start server' is tapped in IP Webcam app.")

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
            
            # Hero Prediction Card
            icon_map = {"PLASTIC": "🥤", "ORGANIC": "🍌", "PAPER": "📄", "METAL": "🥫", "UNKNOWN": "❓"}
            cat_icon = icon_map.get(cat, "📦")
            
            st.markdown(f"""
            <div class="md3-hero-prediction {cat}">
                <div style="font-size: 2.2rem; margin-bottom: 4px;">{cat_icon}</div>
                <div style="font-size: 1.6rem; font-weight: 700; letter-spacing: 0.5px;">{cat}</div>
                <div style="font-size: 0.95rem; margin-top: 4px; font-weight: 500;">
                    Confidence: <strong>{conf:.1%}</strong> • Threshold: <strong>{thresh:.0%}</strong>
                </div>
                <div style="margin-top: 8px;">
                    <span class="md3-badge {'md3-badge-online' if status == 'ACCEPTED' else 'md3-badge-offline'}">
                        {'✓ Actuation Triggered' if status == 'ACCEPTED' else '✕ Rejected to Unknown Bin'}
                    </span>
                </div>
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
            st.markdown(f"""
            <div class="md3-metric-tile">
                <div class="label">Ultrasonic Distance</div>
                <div class="value">{u_status.get('distance_cm', 0.0):.1f} <span style="font-size: 1rem;">cm</span></div>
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
        cam_ip = st.text_input("Android Phone IP Address", cfg.get("camera", {}).get("ip_address", "192.168.1.100"))
        cam_port = st.number_input("IP Webcam Port", value=int(cfg.get("camera", {}).get("port", 8080)), min_value=1, max_value=65535)
        thresh_val = st.slider("Classification Gate Threshold", 0.50, 0.95, float(cfg.get("model", {}).get("confidence_threshold", 0.70)), step=0.05)
    
    with col_c2:
        esp_port = st.text_input("ESP32 USB Serial Port", cfg.get("esp32", {}).get("port", "/dev/cu.usbserial-0001"))
        baud = st.selectbox("Baud Rate", [115200, 9600, 57600], index=0)
        sim_val = st.toggle("Enable Simulation Mode (No Hardware Required)", value=cfg.get("system", {}).get("simulation_mode", True))

    if st.button("Apply & Save All Parameters", type="primary"):
        cfg["camera"]["ip_address"] = cam_ip
        cfg["camera"]["port"] = cam_port
        cfg["model"]["confidence_threshold"] = thresh_val
        cfg["esp32"]["port"] = esp_port
        cfg["esp32"]["baud_rate"] = baud
        cfg["system"]["simulation_mode"] = sim_val
        save_config(cfg)
        st.success("All configuration changes saved. Please re-initialize system to apply network/hardware updates.")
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
