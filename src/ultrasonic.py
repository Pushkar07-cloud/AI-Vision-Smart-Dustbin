"""
Ultrasonic Sensor Module
Handles HC-SR04 distance sensor data from ESP32.
Object detection is performed by the ESP32 and reported over serial.
"""

import json
import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class UltrasonicSensor:
    """
    Manages ultrasonic sensor readings from ESP32.
    
    The HC-SR04 is connected to the ESP32 (not directly to the Mac).
    The ESP32 firmware reads the sensor and reports distance over serial.
    This module interprets those readings.
    """
    
    def __init__(self, config_path: str = "config/settings.json"):
        self.config = self._load_config(config_path)
        esp_cfg = self.config["esp32"]
        
        self.detection_distance_cm = esp_cfg.get("object_detection_distance_cm", 15)
        self.simulation_mode = self.config.get("system", {}).get("simulation_mode", False)
        
        self.last_distance = None
        self.object_detected = False
        self.last_reading_time = 0
        
        # Simulation state
        self._sim_object_present = False
        self._sim_distance = 100.0
    
    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r") as f:
            return json.load(f)
    
    def parse_distance_reading(self, serial_data: str) -> Optional[float]:
        """
        Parse a distance reading from ESP32 serial output.
        Expected format: DIST:XX.X (distance in cm)
        """
        try:
            if serial_data.startswith("DIST:"):
                distance = float(serial_data.split(":")[1])
                self.last_distance = distance
                self.last_reading_time = time.time()
                self.object_detected = distance <= self.detection_distance_cm
                return distance
        except (ValueError, IndexError) as e:
            logger.warning(f"Failed to parse distance reading: {serial_data} - {e}")
        
        return None
    
    def is_object_detected(self) -> bool:
        """Check if an object is within detection range."""
        if self.simulation_mode:
            return self._sim_object_present
        return self.object_detected
    
    def get_distance(self) -> Optional[float]:
        """Get the last measured distance in cm."""
        if self.simulation_mode:
            return self._sim_distance
        return self.last_distance
    
    def simulate_object(self, present: bool = True, distance: float = 5.0):
        """Simulate object detection for testing."""
        self._sim_object_present = present
        self._sim_distance = distance if present else 100.0
        self.object_detected = present
        self.last_distance = self._sim_distance
        self.last_reading_time = time.time()
        logger.info(f"[SIMULATION] Object {'detected' if present else 'removed'} at {self._sim_distance} cm")
    
    def get_status(self) -> dict:
        """Get sensor status."""
        return {
            "object_detected": self.is_object_detected(),
            "distance_cm": self.get_distance(),
            "detection_threshold_cm": self.detection_distance_cm,
            "simulation_mode": self.simulation_mode,
            "last_reading_time": self.last_reading_time,
        }


class FillLevelMonitor:
    """
    Monitor compartment fill levels.
    
    NOTE: With a single HC-SR04 sensor, we can only monitor one compartment
    at a time (or the input area). Full fill-level monitoring requires
    additional sensors (one per compartment).
    
    This class tracks estimated fill levels based on item counts as a
    basic approximation.
    """
    
    def __init__(self, compartment_height_cm: float = 30.0):
        self.compartment_height = compartment_height_cm
        self.item_counts = {"PLASTIC": 0, "ORGANIC": 0, "PAPER": 0, "METAL": 0}
        
        # Rough item volume estimates (percentage per item)
        self.volume_per_item = {
            "PLASTIC": 5.0,   # ~5% per plastic bottle
            "ORGANIC": 3.0,   # ~3% per organic item
            "PAPER": 2.0,     # ~2% per paper item
            "METAL": 4.0,     # ~4% per metal can
        }
    
    def record_item(self, category: str):
        """Record that an item was sorted into a category."""
        category = category.upper()
        if category in self.item_counts:
            self.item_counts[category] += 1
    
    def get_estimated_fill_level(self, category: str) -> float:
        """Get estimated fill level as percentage (0-100)."""
        category = category.upper()
        if category not in self.item_counts:
            return 0.0
        
        count = self.item_counts[category]
        volume_per = self.volume_per_item.get(category, 3.0)
        level = min(100.0, count * volume_per)
        return round(level, 1)
    
    def get_all_fill_levels(self) -> dict:
        """Get estimated fill levels for all compartments."""
        return {
            cat: self.get_estimated_fill_level(cat)
            for cat in self.item_counts
        }
    
    def is_compartment_full(self, category: str, threshold: float = 90.0) -> bool:
        """Check if a compartment is estimated to be full."""
        return self.get_estimated_fill_level(category) >= threshold
    
    def reset(self):
        """Reset all counters."""
        self.item_counts = {k: 0 for k in self.item_counts}


if __name__ == "__main__":
    # Test ultrasonic sensor simulation
    sensor = UltrasonicSensor()
    print("Ultrasonic Sensor Test (Simulation Mode)")
    print(f"Status: {json.dumps(sensor.get_status(), indent=2)}")
    
    sensor.simulate_object(True, 8.0)
    print(f"\nAfter simulating object at 8cm:")
    print(f"  Object detected: {sensor.is_object_detected()}")
    print(f"  Distance: {sensor.get_distance()} cm")
    
    sensor.simulate_object(False)
    print(f"\nAfter removing object:")
    print(f"  Object detected: {sensor.is_object_detected()}")
    print(f"  Distance: {sensor.get_distance()} cm")
    
    # Test fill level monitor
    print("\n\nFill Level Monitor Test")
    monitor = FillLevelMonitor()
    for _ in range(5):
        monitor.record_item("PLASTIC")
    for _ in range(10):
        monitor.record_item("PAPER")
    
    levels = monitor.get_all_fill_levels()
    print(f"Fill levels: {levels}")
