"""
Camera Module - Android IP Camera Integration
Connects to an Android phone running IP Webcam app over local Wi-Fi.
"""

import os
import cv2
import numpy as np
import requests
import time
import json
import logging
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class CameraManager:
    """Manages connection to Android IP Webcam camera."""

    def __init__(self, config_path: str = "config/settings.json"):
        self.config = self._load_config(config_path)
        cam_cfg = self.config["camera"]
        
        self.ip = cam_cfg["ip_address"]
        self.port = cam_cfg["port"]
        self.stream_url = cam_cfg["stream_url_template"].format(ip=self.ip, port=self.port)
        self.snapshot_url = cam_cfg["snapshot_url_template"].format(ip=self.ip, port=self.port)
        self.resolution = (cam_cfg["resolution"]["width"], cam_cfg["resolution"]["height"])
        self.capture_interval = cam_cfg["capture_interval_seconds"]
        self.timeout = cam_cfg["connection_timeout_seconds"]
        self.max_retries = cam_cfg["max_retries"]
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.connected = False
        self.last_capture_time = 0
        self.last_frame: Optional[np.ndarray] = None
        self.simulation_mode = self.config.get("system", {}).get("simulation_mode", False)
        self.is_cloud = bool(os.getenv("RENDER") or os.getenv("DYNO"))
        if self.is_cloud:
            self.timeout = 0.5
            self.max_retries = 1
        self.session = requests.Session()
    
    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r") as f:
            return json.load(f)
    
    def _is_private_ip(self, ip_str: str) -> bool:
        """Check if an IP address belongs to RFC 1918 private space."""
        import ipaddress
        try:
            return ipaddress.ip_address(ip_str).is_private
        except ValueError:
            return False

    def connect(self) -> bool:
        """Connect to the IP camera stream."""
        if self.simulation_mode:
            logger.info("Camera running in SIMULATION mode")
            self.connected = True
            return True
        
        if self.is_cloud:
            logger.info("Cloud environment detected (Render). Private LAN camera disabled to prevent timeouts.")
            self.connected = False
            return False
        
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Connecting to camera at {self.stream_url} (attempt {attempt + 1}/{self.max_retries})")
                
                # Test connection with fast snapshot
                response = self.session.get(self.snapshot_url, timeout=self.timeout)
                if response.status_code == 200:
                    self.connected = True
                    logger.info("Camera connected successfully via snapshot/stream API!")
                    return True
                        
            except requests.exceptions.RequestException as e:
                logger.warning(f"Connection attempt {attempt + 1} failed: {e}")
                time.sleep(0.5)
        
        logger.error(f"Failed to connect to camera after {self.max_retries} attempts")
        self.connected = False
        return False
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame from the camera with ultra-low latency."""
        if self.simulation_mode:
            return self._generate_simulation_frame()
        
        # In cloud environments (Render), avoid polling unreachable RFC 1918 LAN IPs
        if self.is_cloud and self._is_private_ip(self.ip):
            logger.debug(f"Cloud mode active: skipping unreachable LAN IP {self.ip}")
            return None
        
        # Fast snapshot fetch via HTTP (zero stream buffering lag)
        for url in [self.snapshot_url, f"http://{self.ip}:{self.port}/photo.jpg"]:
            try:
                response = self.session.get(url, timeout=1.5)
                if response.status_code == 200 and len(response.content) > 1000:
                    img_array = np.frombuffer(response.content, dtype=np.uint8)
                    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    if frame is not None:
                        frame = cv2.resize(frame, self.resolution)
                        self.last_frame = frame
                        self.last_capture_time = time.time()
                        self.connected = True
                        return frame
            except Exception as e:
                logger.debug(f"Capture attempt failed for {url}: {e}")
        
        # Fallback to VideoCapture if opened
        try:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    frame = cv2.resize(frame, self.resolution)
                    self.last_frame = frame
                    self.last_capture_time = time.time()
                    self.connected = True
                    return frame
        except Exception as e:
            logger.error(f"VideoCapture read failed: {e}")
        
        return None
    
    def capture_for_classification(self, force: bool = False) -> Optional[np.ndarray]:
        """Capture a frame suitable for ML classification.
        Respects the capture interval unless force=True."""
        current_time = time.time()
        if not force and (current_time - self.last_capture_time < self.capture_interval):
            return None  # Too soon since last capture
        
        frame = self.capture_frame()
        if frame is not None:
            # Convert to RGB for the ML model (OpenCV uses BGR)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame_rgb
        return None
    
    def _generate_simulation_frame(self) -> np.ndarray:
        """Generate a simulated camera frame for testing."""
        frame = np.random.randint(100, 200, (*self.resolution[::-1], 3), dtype=np.uint8)
        # Add a text overlay so we know it's simulated
        cv2.putText(frame, "SIMULATION MODE", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"Time: {time.strftime('%H:%M:%S')}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        self.last_frame = frame
        self.last_capture_time = time.time()
        return frame
    
    def get_display_frame(self) -> Optional[np.ndarray]:
        """Get the last captured frame for display purposes."""
        if self.last_frame is not None:
            return self.last_frame.copy()
        return self.capture_frame()
    
    def save_frame(self, frame: np.ndarray, path: str) -> bool:
        """Save a frame to disk."""
        try:
            cv2.imwrite(path, frame)
            logger.info(f"Frame saved to {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save frame: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from the camera."""
        if self.cap:
            self.cap.release()
            self.cap = None
        self.connected = False
        logger.info("Camera disconnected")
    
    def is_connected(self) -> bool:
        """Check if camera is connected."""
        return self.connected
    
    def update_config(self, ip: str = None, port: int = None):
        """Update camera connection parameters."""
        if ip:
            self.ip = ip
        if port:
            self.port = port
        
        cam_cfg = self.config["camera"]
        self.stream_url = cam_cfg["stream_url_template"].format(ip=self.ip, port=self.port)
        self.snapshot_url = cam_cfg["snapshot_url_template"].format(ip=self.ip, port=self.port)
    
    def __del__(self):
        self.disconnect()


def test_camera_connection(config_path: str = "config/settings.json"):
    """Utility function to test camera connection."""
    cam = CameraManager(config_path)
    
    print("=" * 50)
    print("CAMERA CONNECTION TEST")
    print("=" * 50)
    print(f"Stream URL: {cam.stream_url}")
    print(f"Snapshot URL: {cam.snapshot_url}")
    print()
    
    if cam.connect():
        print("✅ Camera connected!")
        frame = cam.capture_frame()
        if frame is not None:
            print(f"✅ Frame captured: {frame.shape}")
            cam.save_frame(frame, "data/test_capture.jpg")
            print("✅ Test image saved to data/test_capture.jpg")
        else:
            print("❌ Failed to capture frame")
    else:
        print("❌ Camera connection failed")
        print("\nTroubleshooting:")
        print("1. Install 'IP Webcam' app on your Android phone")
        print("2. Open the app and tap 'Start server'")
        print("3. Note the IP address shown (e.g., 192.168.1.100:8080)")
        print("4. Update config/settings.json with your phone's IP and port")
        print("5. Make sure phone and MacBook are on the same Wi-Fi network")
    
    cam.disconnect()


if __name__ == "__main__":
    test_camera_connection()
