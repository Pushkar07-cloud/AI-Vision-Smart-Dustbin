"""
Streamlit Dashboard for AI Smart Waste Sorting System
Run with: streamlit run dashboard/app.py
"""

import sys
import os
import time
import json
import csv
from datetime import datetime
from pathlib import Path

# Add parent and src directories to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Import project modules
from src.camera import CameraManager
from src.predict import WasteClassifier
from src.esp32_controller import ESP32Controller
from src.ultrasonic import UltrasonicSensor, FillLevelMonitor
from src.sorting_logic import SortingSystem

# ============ PAGE CONFIG ============
st.set_page_config(
    page_title="🗑️ AI Smart Dustbin",
    page_icon="🗑️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============ CUSTOM CSS ============
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 20px;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .status-ok { color: #00c853; font-weight: bold; }
    .status-err { color: #ff1744; font-weight: bold; }
    .category-plastic { color: #2196F3; }
    .category-organic { color: #4CAF50; }
    .category-paper { color: #FF9800; }
    .category-metal { color: #9E9E9E; }
</style>
""", unsafe_allow_html=True)

# ============ CONFIG ============
CONFIG_PATH = "config/settings.json"
HISTORY_FILE = "data/classification_history.csv"


def load_config():
    try:
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def get_sorting_system():
    """Get or create the sorting system singleton."""
    if "sorting_system" not in st.session_state:
        st.session_state.sorting_system = SortingSystem(CONFIG_PATH)
    return st.session_state.sorting_system


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "initialized": False,
        "classification_active": False,
        "camera_connected": False,
        "esp32_connected": False,
        "model_loaded": False,
        "last_prediction": None,
        "auto_classify": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_history():
    """Load classification history from CSV."""
    if os.path.exists(HISTORY_FILE):
        try:
            df = pd.read_csv(HISTORY_FILE)
            return df
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


# ============ MAIN APP ============
def main():
    init_session_state()
    system = get_sorting_system()
    
    # Header
    st.markdown('<p class="main-header">🗑️ AI Smart Waste Segregation Dustbin</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Intelligent Waste Classification & Sorting System</p>', unsafe_allow_html=True)
    
    # ============ SIDEBAR ============
    with st.sidebar:
        st.header("⚙️ System Controls")
        
        # Initialize button
        if st.button("🔌 Initialize System", use_container_width=True):
            with st.spinner("Initializing components..."):
                status = system.initialize()
                st.session_state.initialized = True
                st.session_state.model_loaded = status.get("model") == "OK"
                st.session_state.camera_connected = status.get("camera") == "OK"
                st.session_state.esp32_connected = status.get("esp32") == "OK"
                
                for comp, state in status.items():
                    if state == "OK":
                        st.success(f"✅ {comp}")
                    else:
                        st.error(f"❌ {comp}")
        
        st.divider()
        
        # Camera controls
        st.subheader("📷 Camera")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Start", key="cam_start", use_container_width=True):
                if system.camera.connect():
                    st.session_state.camera_connected = True
                    st.success("Camera started")
                else:
                    st.error("Camera failed")
        with col2:
            if st.button("⏹️ Stop", key="cam_stop", use_container_width=True):
                system.camera.disconnect()
                st.session_state.camera_connected = False
        
        st.divider()
        
        # Classification controls
        st.subheader("🧠 Classification")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Start", key="cls_start", use_container_width=True):
                system.start_classification()
                st.session_state.classification_active = True
        with col2:
            if st.button("⏹️ Stop", key="cls_stop", use_container_width=True):
                system.stop_classification()
                st.session_state.classification_active = False
        
        st.divider()
        
        # Servo controls
        st.subheader("🔧 Manual Servo Test")
        servo_cols = st.columns(2)
        commands = ["PLASTIC", "ORGANIC", "PAPER", "METAL"]
        colors = ["🔵", "🟢", "🟠", "⚪"]
        
        for i, (cmd, color) in enumerate(zip(commands, colors)):
            with servo_cols[i % 2]:
                if st.button(f"{color} {cmd}", key=f"servo_{cmd}", use_container_width=True):
                    response = system.esp32.send_command(cmd)
                    if response:
                        st.info(f"→ {response}")
                    else:
                        st.error("No response")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🏠 HOME", use_container_width=True):
                system.reset_home()
                st.success("Servo homed")
        with col2:
            if st.button("🛑 E-STOP", key="estop", use_container_width=True, type="primary"):
                system.emergency_stop()
                st.error("EMERGENCY STOP!")
        
        st.divider()
        
        # Configuration
        st.subheader("📋 Configuration")
        config = load_config()
        
        sim_mode = st.checkbox("Simulation Mode", 
                               value=config.get("system", {}).get("simulation_mode", True))
        confidence = st.slider("Confidence Threshold", 0.0, 1.0,
                              config.get("model", {}).get("confidence_threshold", 0.70), 0.05)
        
        cam_ip = st.text_input("Camera IP", config.get("camera", {}).get("ip_address", "192.168.1.100"))
        cam_port = st.text_input("Camera Port", str(config.get("camera", {}).get("port", 8080)))
        esp_port = st.text_input("ESP32 Port", config.get("esp32", {}).get("port", "/dev/cu.usbserial-0001"))
        
        if st.button("💾 Save Config", use_container_width=True):
            config["system"]["simulation_mode"] = sim_mode
            config["model"]["confidence_threshold"] = confidence
            config["camera"]["ip_address"] = cam_ip
            config["camera"]["port"] = int(cam_port)
            config["esp32"]["port"] = esp_port
            with open(CONFIG_PATH, "w") as f:
                json.dump(config, f, indent=4)
            st.success("Configuration saved!")
            st.rerun()
    
    # ============ MAIN CONTENT ============
    
    # Status bar
    status_cols = st.columns(5)
    with status_cols[0]:
        cam_status = "🟢 Connected" if st.session_state.camera_connected else "🔴 Disconnected"
        st.metric("📷 Camera", cam_status)
    with status_cols[1]:
        esp_status = "🟢 Connected" if st.session_state.esp32_connected else "🔴 Disconnected"
        st.metric("🔌 ESP32", esp_status)
    with status_cols[2]:
        model_status = "🟢 Loaded" if st.session_state.model_loaded else "🔴 Not Loaded"
        st.metric("🧠 Model", model_status)
    with status_cols[3]:
        cls_status = "🟢 Active" if st.session_state.classification_active else "🔴 Inactive"
        st.metric("⚡ Classification", cls_status)
    with status_cols[4]:
        sys_status = system.get_system_status()
        mode = "🔄 Simulation" if sys_status.get("simulation_mode") else "🔧 Hardware"
        st.metric("🖥️ Mode", mode)
    
    st.divider()
    
    # Main content area
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("📷 Camera Feed & Classification")
        
        # Classify button
        if st.button("📸 Capture & Classify", use_container_width=True, type="primary"):
            if st.session_state.model_loaded or system.classifier.load_model():
                st.session_state.model_loaded = True
                # Get frame
                if system.camera.is_connected():
                    frame = system.camera.capture_for_classification()
                    if frame is None:
                        # Force capture
                        system.camera.last_capture_time = 0
                        frame = system.camera.capture_for_classification()
                    
                    if frame is not None:
                        result = system.classifier.predict(frame)
                        st.session_state.last_prediction = result
                        
                        # Sort if accepted
                        if result["status"] == "ACCEPTED" and system.esp32.is_connected():
                            system.esp32.sort_waste(result["category"])
                        
                        # Record
                        system.total_items += 1
                        cat = result["category"]
                        system.category_counts[cat] = system.category_counts.get(cat, 0) + 1
                        system._record_event(result, "OK" if result["status"] == "ACCEPTED" else "SKIPPED")
                    else:
                        st.warning("No frame captured")
                else:
                    st.warning("Camera not connected")
            else:
                st.error("Model not loaded. Train the model first!")
        
        # Display last prediction
        pred = st.session_state.last_prediction
        if pred:
            pred_col1, pred_col2, pred_col3 = st.columns(3)
            
            category_colors = {
                "PLASTIC": "blue", "ORGANIC": "green", 
                "PAPER": "orange", "METAL": "red", "UNKNOWN": "gray"
            }
            category_icons = {
                "PLASTIC": "🔵", "ORGANIC": "🟢",
                "PAPER": "🟠", "METAL": "⚪", "UNKNOWN": "❓"
            }
            
            cat = pred["category"]
            with pred_col1:
                st.metric(
                    "Predicted Category",
                    f"{category_icons.get(cat, '❓')} {cat}"
                )
            with pred_col2:
                st.metric(
                    "Confidence",
                    f"{pred['confidence']:.1%}"
                )
            with pred_col3:
                st.metric(
                    "Status",
                    "✅ ACCEPTED" if pred["status"] == "ACCEPTED" else "❌ REJECTED"
                )
            
            # Confidence bar chart
            if pred.get("all_scores"):
                scores_df = pd.DataFrame(
                    list(pred["all_scores"].items()),
                    columns=["Category", "Confidence"]
                )
                fig = px.bar(scores_df, x="Category", y="Confidence",
                           color="Category",
                           color_discrete_map={
                               "plastic": "#2196F3", "organic": "#4CAF50",
                               "paper": "#FF9800", "metal": "#9E9E9E"
                           },
                           title="Classification Confidence Scores")
                fig.add_hline(y=pred.get("threshold", 0.7), 
                            line_dash="dash", line_color="red",
                            annotation_text="Threshold")
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
        # Camera feed placeholder
        if system.camera.is_connected():
            frame = system.camera.get_display_frame()
            if frame is not None:
                import cv2
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                st.image(frame_rgb, caption="Camera Feed", use_container_width=True)
    
    with col_right:
        st.subheader("📊 Waste Statistics")
        
        # Category counts
        sys_status = system.get_system_status()
        counts = sys_status["category_counts"]
        total = sys_status["total_items"]
        
        st.metric("Total Items Classified", total)
        
        stat_cols = st.columns(2)
        categories_display = [
            ("🔵 Plastic", counts.get("PLASTIC", 0), "#2196F3"),
            ("🟢 Organic", counts.get("ORGANIC", 0), "#4CAF50"),
            ("🟠 Paper", counts.get("PAPER", 0), "#FF9800"),
            ("⚪ Metal", counts.get("METAL", 0), "#9E9E9E"),
        ]
        
        for i, (name, count, color) in enumerate(categories_display):
            with stat_cols[i % 2]:
                st.metric(name, count)
        
        # Pie chart
        if total > 0:
            pie_data = {k: v for k, v in counts.items() if k != "UNKNOWN" and v > 0}
            if pie_data:
                fig = px.pie(
                    names=list(pie_data.keys()),
                    values=list(pie_data.values()),
                    color=list(pie_data.keys()),
                    color_discrete_map={
                        "PLASTIC": "#2196F3", "ORGANIC": "#4CAF50",
                        "PAPER": "#FF9800", "METAL": "#9E9E9E"
                    },
                    title="Waste Distribution"
                )
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
        
        # Fill levels
        st.subheader("📦 Estimated Fill Levels")
        fill_levels = sys_status.get("fill_levels", {})
        for cat, level in fill_levels.items():
            st.progress(min(level / 100.0, 1.0), text=f"{cat}: {level:.0f}%")
    
    # ============ HISTORY TABLE ============
    st.divider()
    st.subheader("📋 Classification History")
    
    history_df = load_history()
    if not history_df.empty:
        # Show most recent first
        display_df = history_df.tail(50).iloc[::-1]
        display_cols = ["timestamp", "category", "confidence", "status", "servo_response"]
        available_cols = [c for c in display_cols if c in display_df.columns]
        
        if available_cols:
            st.dataframe(display_df[available_cols], use_container_width=True, height=300)
        
        # Time series chart
        if "timestamp" in history_df.columns and len(history_df) > 1:
            try:
                history_df["timestamp"] = pd.to_datetime(history_df["timestamp"])
                history_df["hour"] = history_df["timestamp"].dt.floor("h")
                hourly = history_df.groupby(["hour", "category"]).size().reset_index(name="count")
                
                fig = px.bar(hourly, x="hour", y="count", color="category",
                           title="Classifications Over Time",
                           color_discrete_map={
                               "PLASTIC": "#2196F3", "ORGANIC": "#4CAF50",
                               "PAPER": "#FF9800", "METAL": "#9E9E9E", "UNKNOWN": "#757575"
                           })
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass
    else:
        st.info("No classification history yet. Start classifying waste items!")
    
    # Footer
    st.divider()
    st.caption("🗑️ AI Smart Waste Segregation Dustbin | BTech Robotics & AI Project")


if __name__ == "__main__":
    main()
