"""
Sorting Logic Module
Orchestrates the waste sorting pipeline:
camera → classification → ESP32 command → recording.
"""

import os
import csv
import json
import time
import logging
from datetime import datetime
from typing import Optional
from pathlib import Path

import numpy as np

try:
    from src.camera import CameraManager
    from src.predict import WasteClassifier
    from src.esp32_controller import ESP32Controller
    from src.ultrasonic import UltrasonicSensor, FillLevelMonitor
except ImportError:
    from camera import CameraManager
    from predict import WasteClassifier
    from esp32_controller import ESP32Controller
    from ultrasonic import UltrasonicSensor, FillLevelMonitor

logger = logging.getLogger(__name__)


class SortingSystem:
    """
    Main sorting system that integrates all components.
    """
    
    def __init__(self, config_path: str = "config/settings.json"):
        self.config_path = config_path
        self.config = self._load_config(config_path)
        
        # Initialize components
        self.camera = CameraManager(config_path)
        self.classifier = WasteClassifier(config_path)
        self.esp32 = ESP32Controller(config_path)
        self.ultrasonic = UltrasonicSensor(config_path)
        self.fill_monitor = FillLevelMonitor()
        
        # State
        self.running = False
        self.classification_active = False
        self.total_items = 0
        self.category_counts = {"PLASTIC": 0, "ORGANIC": 0, "PAPER": 0, "METAL": 0, "UNKNOWN": 0}
        
        # History
        self.history_file = self.config["dashboard"]["history_file"]
        self._init_history_file()
        
        # Load existing counts from history
        self._load_counts_from_history()
    
    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r") as f:
            return json.load(f)
    
    def _init_history_file(self):
        """Initialize the CSV history file if it doesn't exist."""
        os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
        if not os.path.exists(self.history_file):
            with open(self.history_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "category", "confidence", "status",
                    "servo_response", "all_scores"
                ])
    
    def _load_counts_from_history(self):
        """Load existing classification counts from history file."""
        if not os.path.exists(self.history_file):
            return
        try:
            with open(self.history_file, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cat = row.get("category", "UNKNOWN")
                    if cat in self.category_counts:
                        self.category_counts[cat] += 1
                    self.total_items += 1
        except Exception as e:
            logger.warning(f"Could not load history: {e}")
    
    def initialize(self) -> dict:
        """Initialize all components. Returns status of each."""
        status = {}
        
        # Load ML model
        model_ok = self.classifier.load_model()
        status["model"] = "OK" if model_ok else "FAILED"
        
        # Connect camera
        camera_ok = self.camera.connect()
        status["camera"] = "OK" if camera_ok else "FAILED"
        
        # Connect ESP32
        esp32_ok = self.esp32.connect()
        status["esp32"] = "OK" if esp32_ok else "FAILED"
        
        logger.info(f"System initialization: {status}")
        return status
    
    def process_single_item(self) -> Optional[dict]:
        """
        Process a single waste item through the full pipeline.
        
        Returns:
            dict with classification result and sorting status,
            or None if no item was processed.
        """
        if not self.classification_active:
            return None
        
        # 1. Check if object is detected (via ultrasonic or manual trigger)
        # In simulation or without sensor, we just capture
        
        # 2. Capture image
        frame = self.camera.capture_for_classification()
        if frame is None:
            return None  # No new frame available
        
        # 3. Classify
        result = self.classifier.predict(frame)
        
        # 4. Record the classification
        servo_response = "N/A"
        
        if result["status"] == "ACCEPTED":
            category = result["category"]
            
            # Check if compartment is full
            if self.fill_monitor.is_compartment_full(category):
                logger.warning(f"Compartment {category} is estimated to be full!")
                result["warning"] = f"Compartment {category} may be full"
            
            # 5. Send command to ESP32
            if self.esp32.is_connected():
                success = self.esp32.sort_waste(category)
                servo_response = "OK" if success else "FAILED"
                
                if not success:
                    logger.error(f"Failed to sort waste to {category}")
                    result["servo_status"] = "FAILED"
                else:
                    result["servo_status"] = "OK"
                    self.fill_monitor.record_item(category)
            else:
                logger.warning("ESP32 not connected - sorting skipped")
                result["servo_status"] = "DISCONNECTED"
                servo_response = "DISCONNECTED"
            
            # Update counts
            self.category_counts[category] = self.category_counts.get(category, 0) + 1
        else:
            # REJECTED or ERROR - don't sort
            self.category_counts["UNKNOWN"] = self.category_counts.get("UNKNOWN", 0) + 1
            result["servo_status"] = "SKIPPED"
            servo_response = "SKIPPED"
        
        self.total_items += 1
        
        # 6. Save to history
        self._record_event(result, servo_response)
        
        logger.info(f"Item #{self.total_items}: {result['category']} "
                     f"({result['confidence']:.2%}) - {result['status']}")
        
        return result
    
    def _record_event(self, result: dict, servo_response: str):
        """Record a classification event to the history CSV."""
        try:
            with open(self.history_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(),
                    result.get("category", "UNKNOWN"),
                    result.get("confidence", 0.0),
                    result.get("status", "ERROR"),
                    servo_response,
                    json.dumps(result.get("all_scores", {}))
                ])
        except Exception as e:
            logger.error(f"Failed to record event: {e}")
    
    def start_classification(self):
        """Start the classification loop."""
        self.classification_active = True
        logger.info("Classification STARTED")
    
    def stop_classification(self):
        """Stop the classification loop."""
        self.classification_active = False
        logger.info("Classification STOPPED")
    
    def emergency_stop(self):
        """Emergency stop - halt all operations."""
        self.classification_active = False
        self.esp32.emergency_stop()
        logger.warning("EMERGENCY STOP - All operations halted")
    
    def reset_home(self):
        """Reset servo to home and clear emergency stop."""
        self.esp32.go_home()
    
    def get_system_status(self) -> dict:
        """Get complete system status."""
        return {
            "classification_active": self.classification_active,
            "camera_connected": self.camera.is_connected(),
            "esp32_connected": self.esp32.is_connected(),
            "model_loaded": self.classifier.is_loaded(),
            "total_items": self.total_items,
            "category_counts": self.category_counts.copy(),
            "fill_levels": self.fill_monitor.get_all_fill_levels(),
            "esp32_status": self.esp32.get_status(),
            "ultrasonic_status": self.ultrasonic.get_status(),
            "simulation_mode": self.config.get("system", {}).get("simulation_mode", False),
        }
    
    def get_history(self, limit: int = 50) -> list:
        """Get recent classification history."""
        history = []
        try:
            if os.path.exists(self.history_file):
                with open(self.history_file, "r") as f:
                    reader = csv.DictReader(f)
                    history = list(reader)
                # Return most recent entries
                return history[-limit:]
        except Exception as e:
            logger.error(f"Failed to read history: {e}")
        return history
    
    def shutdown(self):
        """Gracefully shut down all components."""
        logger.info("Shutting down sorting system...")
        self.classification_active = False
        self.esp32.disconnect()
        self.camera.disconnect()
        logger.info("System shutdown complete")


def run_sorting_loop(config_path: str = "config/settings.json"):
    """Run the sorting system in a continuous loop (CLI mode)."""
    logging.basicConfig(level=logging.INFO, 
                       format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    
    system = SortingSystem(config_path)
    
    print("=" * 60)
    print("  AI SMART WASTE SORTING SYSTEM")
    print("=" * 60)
    
    # Initialize
    status = system.initialize()
    print(f"\nInitialization Status:")
    for component, state in status.items():
        icon = "✅" if state == "OK" else "❌"
        print(f"  {icon} {component}: {state}")
    
    # Start classification
    system.start_classification()
    print("\n🔄 Classification active. Press Ctrl+C to stop.\n")
    
    try:
        while True:
            result = system.process_single_item()
            if result:
                print(f"  → {result['category']} ({result['confidence']:.2%}) "
                      f"[{result['status']}] Servo: {result.get('servo_status', 'N/A')}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n\nStopping...")
    finally:
        system.shutdown()
        
        # Print summary
        print("\n" + "=" * 60)
        print("  SESSION SUMMARY")
        print("=" * 60)
        status = system.get_system_status()
        print(f"  Total items processed: {status['total_items']}")
        for cat, count in status['category_counts'].items():
            print(f"    {cat}: {count}")


if __name__ == "__main__":
    run_sorting_loop()
