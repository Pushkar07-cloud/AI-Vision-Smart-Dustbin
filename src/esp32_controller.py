"""
ESP32 Serial Controller
Manages USB serial communication with the ESP32 for servo control.
"""

import os
import json
import time
import logging
import threading
from typing import Optional
import requests

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

logger = logging.getLogger(__name__)


# Valid commands
VALID_COMMANDS = {"PLASTIC", "ORGANIC", "PAPER", "METAL", "STOP", "HOME", "STATUS", "CALIBRATE"}


class ESP32Controller:
    """Controls the ESP32 via USB serial or Wi-Fi (HTTP REST)."""
    
    def __init__(self, config_path: str = "config/settings.json"):
        self.config = self._load_config(config_path)
        esp_cfg = self.config["esp32"]
        
        self.connection_type = esp_cfg.get("connection_type", "serial").lower()
        self.wifi_ip = esp_cfg.get("wifi_ip", "192.168.1.105")
        self.wifi_port = esp_cfg.get("wifi_port", 80)
        self.port = esp_cfg["port"]
        self.baud_rate = esp_cfg["baud_rate"]
        self.timeout = esp_cfg["timeout_seconds"]
        self.servo_positions = esp_cfg["servo_positions"]
        
        self.serial_conn: Optional[serial.Serial] = None
        self.connected = False
        self.last_command = None
        self.last_command_time = 0
        self.last_sort_category = None
        self.last_sort_time = 0
        self.simulation_mode = self.config.get("system", {}).get("simulation_mode", False)
        self.is_cloud = bool(os.getenv("RENDER") or os.getenv("DYNO"))
        self._lock = threading.Lock()
        self.session = requests.Session()
        
        # State tracking
        self.current_position = "HOME"
        self.servo_active = False
        self.emergency_stopped = False
    
    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r") as f:
            return json.load(f)
    
    def connect(self) -> bool:
        """Connect to the ESP32 via USB serial or Wi-Fi."""
        if self.simulation_mode:
            logger.info("ESP32 running in SIMULATION mode")
            self.connected = True
            return True
        
        if self.is_cloud:
            logger.info("Cloud environment detected (Render). Private LAN ESP32 disabled to prevent timeouts.")
            self.connected = False
            return False
        
        if self.connection_type == "wifi":
            try:
                url = f"http://{self.wifi_ip}:{self.wifi_port}/status"
                logger.info(f"Connecting to ESP32 over Wi-Fi at {url}...")
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    self.connected = True
                    logger.info(f"ESP32 connected over Wi-Fi: {resp.text}")
                    return True
            except Exception as e:
                logger.error(f"Failed to connect to ESP32 over Wi-Fi ({self.wifi_ip}): {e}")
                self.connected = False
                return False
            return False

        if not SERIAL_AVAILABLE:
            logger.error("pyserial not installed. Install with: pip install pyserial")
            return False
        
        try:
            # Auto-detect ESP32 port if default doesn't work
            port = self._find_esp32_port()
            if port:
                self.port = port
            
            logger.info(f"Connecting to ESP32 on {self.port} at {self.baud_rate} baud...")
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=self.timeout
            )
            
            # Wait for ESP32 to reset after serial connection
            time.sleep(2)
            
            # Flush any startup messages
            self.serial_conn.reset_input_buffer()
            
            # Test connection
            response = self.send_command("STATUS")
            if response:
                self.connected = True
                logger.info(f"ESP32 connected on {self.port}")
                return True
            else:
                # Sometimes first command after reset fails
                time.sleep(1)
                response = self.send_command("STATUS")
                if response:
                    self.connected = True
                    logger.info(f"ESP32 connected on {self.port}")
                    return True
            
            logger.warning("ESP32 connected but not responding to commands")
            self.connected = True  # Port opened, even if no response
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect to ESP32: {e}")
            self.connected = False
            return False
    
    def _find_esp32_port(self) -> Optional[str]:
        """Auto-detect ESP32 serial port."""
        if not SERIAL_AVAILABLE:
            return None
        
        ports = serial.tools.list_ports.comports()
        esp32_keywords = ["CP210", "CH340", "FTDI", "USB", "SLAB", "usbserial", "wchusbserial"]
        
        for port in ports:
            desc = f"{port.description} {port.manufacturer or ''}"
            for keyword in esp32_keywords:
                if keyword.lower() in desc.lower():
                    logger.info(f"Found potential ESP32 port: {port.device} ({port.description})")
                    return port.device
        
        logger.warning("No ESP32 port auto-detected. Using configured port.")
        return None
    
    def send_command(self, command: str) -> Optional[str]:
        """Send a command to the ESP32 and wait for acknowledgement."""
        command = command.strip().upper()
        
        if command not in VALID_COMMANDS:
            logger.error(f"Invalid command: {command}")
            return None
        
        if self.emergency_stopped and command != "HOME":
            logger.warning("Emergency stop active. Send HOME command first.")
            return None
        
        with self._lock:
            if self.simulation_mode or self.is_cloud:
                return self._simulate_command(command)
            
            if self.connection_type == "wifi":
                try:
                    url = f"http://{self.wifi_ip}:{self.wifi_port}/command?cmd={command}"
                    logger.info(f"Sending Wi-Fi command to ESP32: {url}")
                    resp = self.session.get(url, timeout=self.timeout)
                    if resp.status_code == 200:
                        response = resp.text.strip()
                        logger.info(f"ESP32 Wi-Fi response: {response}")
                        self.last_command = command
                        self.last_command_time = time.time()
                        self._update_state(command)
                        return response
                    else:
                        logger.warning(f"ESP32 Wi-Fi returned status {resp.status_code}")
                        return None
                except Exception as e:
                    logger.error(f"Wi-Fi communication error with ESP32: {e}")
                    return None
            
            if not self.serial_conn or not self.serial_conn.is_open:
                logger.error("Serial connection not open")
                return None
            
            try:
                # Send command with newline terminator
                cmd_bytes = (command + "\n").encode("utf-8")
                self.serial_conn.write(cmd_bytes)
                self.serial_conn.flush()
                
                logger.info(f"Sent command: {command}")
                
                # Wait for response
                response = self.serial_conn.readline().decode("utf-8").strip()
                
                if response:
                    logger.info(f"ESP32 response: {response}")
                    self.last_command = command
                    self.last_command_time = time.time()
                    self._update_state(command)
                    return response
                else:
                    logger.warning(f"No response from ESP32 for command: {command}")
                    return None
                    
            except Exception as e:
                logger.error(f"Serial communication error: {e}")
                return None
    
    def _simulate_command(self, command: str) -> str:
        """Simulate ESP32 response for testing."""
        if command == "STATUS":
            response = f"OK:STATUS:POS={self.servo_positions.get(self.current_position, 90)}"
        elif command == "STOP":
            self.emergency_stopped = True
            response = "OK:STOP:EMERGENCY"
        elif command == "HOME":
            self.emergency_stopped = False
            self.current_position = "HOME"
            response = f"OK:HOME:POS={self.servo_positions['HOME']}"
        elif command == "CALIBRATE":
            response = "OK:CALIBRATE:READY"
        else:
            pos = self.servo_positions.get(command, 90)
            response = f"OK:{command}:POS={pos}"
        
        self.last_command = command
        self.last_command_time = time.time()
        self._update_state(command)
        logger.info(f"[SIMULATION] Command: {command} -> Response: {response}")
        time.sleep(0.1)  # Simulate serial delay
        return response
    
    def _update_state(self, command: str):
        """Update internal state after a command."""
        if command in {"PLASTIC", "ORGANIC", "PAPER", "METAL", "HOME"}:
            self.current_position = command
            self.servo_active = True
        elif command == "STOP":
            self.servo_active = False
            self.emergency_stopped = True
    
    def sort_waste(self, category: str) -> bool:
        """
        Execute a complete sorting sequence:
        1. Move servo to category position
        2. Wait for item to slide
        3. Return to home position
        """
        category = category.upper()
        if category not in {"PLASTIC", "ORGANIC", "PAPER", "METAL"}:
            logger.error(f"Invalid waste category: {category}")
            return False
        
        # Prevent duplicate sorting for same item
        if (self.last_sort_category == category and 
            time.time() - self.last_sort_time < 3.0):
            logger.warning(f"Duplicate command prevented: {category}")
            return False
        
        self.last_sort_category = category
        self.last_sort_time = time.time()
        logger.info(f"Sorting waste to: {category}")
        
        # Move to sorting position
        response = self.send_command(category)
        if not response or not response.startswith("OK"):
            logger.error(f"Failed to move servo to {category}")
            return False
        
        # Non-blocking automatic return to HOME in background thread
        # This keeps the UI and evaluation lightning-fast (< 20ms)!
        esp_cfg = self.config["esp32"]
        wait_time = esp_cfg.get("servo_return_delay_ms", 1500) / 1000.0
        
        def _auto_return_home():
            time.sleep(wait_time)
            home_resp = self.send_command("HOME")
            if not home_resp:
                logger.warning("Auto-return servo to HOME failed")
        
        threading.Thread(target=_auto_return_home, daemon=True).start()
        return True
    
    def emergency_stop(self) -> bool:
        """Send emergency stop command."""
        response = self.send_command("STOP")
        if response:
            self.emergency_stopped = True
            logger.warning("EMERGENCY STOP activated!")
            return True
        return False
    
    def go_home(self) -> bool:
        """Return servo to home position and clear emergency stop."""
        response = self.send_command("HOME")
        if response:
            self.emergency_stopped = False
            return True
        return False
    
    def get_status(self) -> dict:
        """Get current controller status."""
        return {
            "connected": self.connected,
            "simulation_mode": self.simulation_mode,
            "current_position": self.current_position,
            "servo_active": self.servo_active,
            "emergency_stopped": self.emergency_stopped,
            "last_command": self.last_command,
            "port": self.port,
        }
    
    def disconnect(self):
        """Disconnect from ESP32."""
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.send_command("HOME")
                time.sleep(0.5)
                self.serial_conn.close()
            except Exception:
                pass
        self.connected = False
        logger.info("ESP32 disconnected")
    
    def is_connected(self) -> bool:
        return self.connected
    
    @staticmethod
    def list_serial_ports() -> list:
        """List all available serial ports."""
        if not SERIAL_AVAILABLE:
            return []
        ports = serial.tools.list_ports.comports()
        return [
            {"device": p.device, "description": p.description, "manufacturer": p.manufacturer}
            for p in ports
        ]
    
    def __del__(self):
        self.disconnect()


def test_esp32(config_path: str = "config/settings.json"):
    """Interactive ESP32 testing utility."""
    controller = ESP32Controller(config_path)
    
    print("=" * 50)
    print("ESP32 CONTROLLER TEST")
    print("=" * 50)
    
    print("\nAvailable serial ports:")
    ports = ESP32Controller.list_serial_ports()
    if ports:
        for p in ports:
            print(f"  {p['device']} - {p['description']}")
    else:
        print("  No serial ports found")
    
    print(f"\nSimulation mode: {controller.simulation_mode}")
    
    if controller.connect():
        print("✅ Connected!")
        
        print("\nTesting commands:")
        for cmd in ["STATUS", "PLASTIC", "HOME", "ORGANIC", "HOME", "PAPER", "HOME", "METAL", "HOME"]:
            response = controller.send_command(cmd)
            print(f"  {cmd} -> {response}")
            time.sleep(0.5)
        
        status = controller.get_status()
        print(f"\nController Status: {json.dumps(status, indent=2)}")
    else:
        print("❌ Connection failed")
    
    controller.disconnect()


if __name__ == "__main__":
    test_esp32()
