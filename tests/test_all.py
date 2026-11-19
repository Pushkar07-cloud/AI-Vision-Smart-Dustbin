#!/usr/bin/env python3
"""
Comprehensive Test Suite for AI Smart Waste Segregation System
Tests all software components. Hardware tests run in simulation mode.
"""

import os
import sys
import json
import unittest
import tempfile
import shutil
from pathlib import Path

import numpy as np

# Add project directories to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))


class TestConfig(unittest.TestCase):
    """Test configuration loading."""
    
    def test_config_file_exists(self):
        config_path = PROJECT_ROOT / "config" / "settings.json"
        self.assertTrue(config_path.exists(), "settings.json should exist")
    
    def test_config_valid_json(self):
        config_path = PROJECT_ROOT / "config" / "settings.json"
        with open(config_path) as f:
            config = json.load(f)
        self.assertIn("camera", config)
        self.assertIn("model", config)
        self.assertIn("esp32", config)
        self.assertIn("dashboard", config)
        self.assertIn("system", config)
    
    def test_config_categories(self):
        config_path = PROJECT_ROOT / "config" / "settings.json"
        with open(config_path) as f:
            config = json.load(f)
        categories = config["model"]["categories"]
        self.assertEqual(sorted(categories), ["metal", "organic", "paper", "plastic"])
    
    def test_config_servo_positions(self):
        config_path = PROJECT_ROOT / "config" / "settings.json"
        with open(config_path) as f:
            config = json.load(f)
        positions = config["esp32"]["servo_positions"]
        for cmd in ["PLASTIC", "ORGANIC", "PAPER", "METAL", "HOME"]:
            self.assertIn(cmd, positions)
            self.assertGreaterEqual(positions[cmd], 0)
            self.assertLessEqual(positions[cmd], 180)


class TestPreprocessing(unittest.TestCase):
    """Test image preprocessing module."""
    
    def test_imports(self):
        from preprocessing import (get_train_transforms, get_val_transforms,
                                   get_inference_transforms, preprocess_single_image)
    
    def test_train_transforms(self):
        from preprocessing import get_train_transforms
        transforms = get_train_transforms(224)
        self.assertIsNotNone(transforms)
    
    def test_val_transforms(self):
        from preprocessing import get_val_transforms
        transforms = get_val_transforms(224)
        self.assertIsNotNone(transforms)
    
    def test_preprocess_single_image(self):
        from preprocessing import preprocess_single_image
        # Create a random RGB image
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        tensor = preprocess_single_image(img, 224)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
    
    def test_image_validation(self):
        from preprocessing import is_valid_image
        # Create a temporary valid image
        from PIL import Image
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            img = Image.fromarray(np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8))
            img.save(f.name)
            self.assertTrue(is_valid_image(f.name))
            os.unlink(f.name)
    
    def test_invalid_image(self):
        from preprocessing import is_valid_image
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(b"not an image")
            f.flush()
            self.assertFalse(is_valid_image(f.name))
            os.unlink(f.name)


class TestCamera(unittest.TestCase):
    """Test camera module in simulation mode."""
    
    def test_camera_init(self):
        from camera import CameraManager
        cam = CameraManager()
        self.assertIsNotNone(cam)
    
    def test_simulation_connect(self):
        from camera import CameraManager
        cam = CameraManager()
        cam.simulation_mode = True
        self.assertTrue(cam.connect())
        self.assertTrue(cam.is_connected())
        cam.disconnect()
    
    def test_simulation_capture(self):
        from camera import CameraManager
        cam = CameraManager()
        cam.simulation_mode = True
        cam.connect()
        frame = cam.capture_frame()
        self.assertIsNotNone(frame)
        self.assertEqual(len(frame.shape), 3)  # H, W, C
        cam.disconnect()
    
    def test_capture_for_classification(self):
        from camera import CameraManager
        cam = CameraManager()
        cam.simulation_mode = True
        cam.connect()
        cam.last_capture_time = 0  # Reset timer
        frame = cam.capture_for_classification()
        self.assertIsNotNone(frame)
        cam.disconnect()
    
    def test_disconnect(self):
        from camera import CameraManager
        cam = CameraManager()
        cam.simulation_mode = True
        cam.connect()
        cam.disconnect()
        self.assertFalse(cam.is_connected())


class TestESP32Controller(unittest.TestCase):
    """Test ESP32 controller in simulation mode."""
    
    def setUp(self):
        from esp32_controller import ESP32Controller
        self.controller = ESP32Controller()
        self.controller.simulation_mode = True
        self.controller.connect()
    
    def tearDown(self):
        self.controller.disconnect()
    
    def test_connect(self):
        self.assertTrue(self.controller.is_connected())
    
    def test_valid_commands(self):
        for cmd in ["PLASTIC", "ORGANIC", "PAPER", "METAL", "HOME", "STATUS"]:
            response = self.controller.send_command(cmd)
            self.assertIsNotNone(response)
            self.assertTrue(response.startswith("OK"))
    
    def test_invalid_command(self):
        response = self.controller.send_command("INVALID")
        self.assertIsNone(response)
    
    def test_emergency_stop(self):
        self.assertTrue(self.controller.emergency_stop())
        self.assertTrue(self.controller.emergency_stopped)
        
        # Commands should be blocked during emergency stop
        response = self.controller.send_command("PLASTIC")
        self.assertIsNone(response)
    
    def test_home_clears_emergency(self):
        self.controller.emergency_stop()
        self.controller.go_home()
        self.assertFalse(self.controller.emergency_stopped)
    
    def test_sort_waste(self):
        result = self.controller.sort_waste("PLASTIC")
        self.assertTrue(result)
    
    def test_duplicate_prevention(self):
        self.controller.sort_waste("PLASTIC")
        # Second sort of same category within 3 seconds should be prevented
        result = self.controller.sort_waste("PLASTIC")
        self.assertFalse(result)
    
    def test_get_status(self):
        status = self.controller.get_status()
        self.assertIn("connected", status)
        self.assertIn("simulation_mode", status)
        self.assertIn("current_position", status)
    
    def test_list_serial_ports(self):
        ports = self.controller.list_serial_ports()
        self.assertIsInstance(ports, list)


class TestUltrasonicSensor(unittest.TestCase):
    """Test ultrasonic sensor module."""
    
    def test_init(self):
        from ultrasonic import UltrasonicSensor
        sensor = UltrasonicSensor()
        self.assertIsNotNone(sensor)
    
    def test_simulation_no_object(self):
        from ultrasonic import UltrasonicSensor
        sensor = UltrasonicSensor()
        sensor.simulation_mode = True
        self.assertFalse(sensor.is_object_detected())
    
    def test_simulation_object_detected(self):
        from ultrasonic import UltrasonicSensor
        sensor = UltrasonicSensor()
        sensor.simulation_mode = True
        sensor.simulate_object(True, 8.0)
        self.assertTrue(sensor.is_object_detected())
        self.assertEqual(sensor.get_distance(), 8.0)
    
    def test_simulation_object_removed(self):
        from ultrasonic import UltrasonicSensor
        sensor = UltrasonicSensor()
        sensor.simulation_mode = True
        sensor.simulate_object(True, 5.0)
        sensor.simulate_object(False)
        self.assertFalse(sensor.is_object_detected())
    
    def test_parse_distance(self):
        from ultrasonic import UltrasonicSensor
        sensor = UltrasonicSensor()
        distance = sensor.parse_distance_reading("DIST:12.5")
        self.assertEqual(distance, 12.5)
    
    def test_parse_invalid(self):
        from ultrasonic import UltrasonicSensor
        sensor = UltrasonicSensor()
        result = sensor.parse_distance_reading("INVALID")
        self.assertIsNone(result)


class TestFillLevelMonitor(unittest.TestCase):
    """Test fill level monitoring."""
    
    def test_init(self):
        from ultrasonic import FillLevelMonitor
        monitor = FillLevelMonitor()
        levels = monitor.get_all_fill_levels()
        for level in levels.values():
            self.assertEqual(level, 0.0)
    
    def test_record_items(self):
        from ultrasonic import FillLevelMonitor
        monitor = FillLevelMonitor()
        monitor.record_item("PLASTIC")
        monitor.record_item("PLASTIC")
        level = monitor.get_estimated_fill_level("PLASTIC")
        self.assertGreater(level, 0)
    
    def test_full_detection(self):
        from ultrasonic import FillLevelMonitor
        monitor = FillLevelMonitor()
        for _ in range(25):
            monitor.record_item("PLASTIC")
        self.assertTrue(monitor.is_compartment_full("PLASTIC"))
    
    def test_reset(self):
        from ultrasonic import FillLevelMonitor
        monitor = FillLevelMonitor()
        monitor.record_item("METAL")
        monitor.reset()
        self.assertEqual(monitor.get_estimated_fill_level("METAL"), 0.0)


class TestWasteClassifier(unittest.TestCase):
    """Test prediction module."""
    
    def test_init(self):
        from predict import WasteClassifier
        classifier = WasteClassifier()
        self.assertIsNotNone(classifier)
        self.assertFalse(classifier.is_loaded())
    
    def test_predict_without_model(self):
        from predict import WasteClassifier
        classifier = WasteClassifier()
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = classifier.predict(img)
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["category"], "UNKNOWN")
    
    def test_predict_with_model(self):
        """Test prediction if model exists."""
        from predict import WasteClassifier
        classifier = WasteClassifier()
        model_path = PROJECT_ROOT / "models" / "waste_classifier.pth"
        
        if model_path.exists():
            loaded = classifier.load_model()
            self.assertTrue(loaded)
            
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            result = classifier.predict(img)
            self.assertIn("category", result)
            self.assertIn("confidence", result)
            self.assertIn("status", result)
            self.assertIn("all_scores", result)
        else:
            self.skipTest("Model not trained yet")


class TestSortingLogic(unittest.TestCase):
    """Test the main sorting logic."""
    
    def test_init(self):
        from sorting_logic import SortingSystem
        system = SortingSystem()
        self.assertIsNotNone(system)
    
    def test_system_status(self):
        from sorting_logic import SortingSystem
        system = SortingSystem()
        status = system.get_system_status()
        self.assertIn("classification_active", status)
        self.assertIn("camera_connected", status)
        self.assertIn("esp32_connected", status)
        self.assertIn("total_items", status)
        self.assertIn("category_counts", status)
    
    def test_start_stop_classification(self):
        from sorting_logic import SortingSystem
        system = SortingSystem()
        system.start_classification()
        self.assertTrue(system.classification_active)
        system.stop_classification()
        self.assertFalse(system.classification_active)
    
    def test_history(self):
        from sorting_logic import SortingSystem
        system = SortingSystem()
        history = system.get_history()
        self.assertIsInstance(history, list)


class TestModelCreation(unittest.TestCase):
    """Test model architecture creation."""
    
    def test_create_model(self):
        from train import create_model
        model = create_model(num_classes=4, pretrained=False)
        self.assertIsNotNone(model)
    
    def test_model_output_shape(self):
        import torch
        from train import create_model
        model = create_model(num_classes=4, pretrained=False)
        model.eval()
        
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
        
        self.assertEqual(output.shape, (1, 4))
    
    def test_model_forward_pass(self):
        import torch
        from train import create_model
        model = create_model(num_classes=4, pretrained=False)
        model.eval()
        
        batch = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            output = model(batch)
        
        self.assertEqual(output.shape, (4, 4))


class TestProjectStructure(unittest.TestCase):
    """Test that all required project files exist."""
    
    def test_source_files(self):
        required_files = [
            "src/camera.py",
            "src/preprocessing.py",
            "src/train.py",
            "src/predict.py",
            "src/esp32_controller.py",
            "src/ultrasonic.py",
            "src/sorting_logic.py",
            "src/main.py",
        ]
        for f in required_files:
            path = PROJECT_ROOT / f
            self.assertTrue(path.exists(), f"Missing: {f}")
    
    def test_esp32_firmware(self):
        self.assertTrue((PROJECT_ROOT / "esp32" / "smart_dustbin.ino").exists())
    
    def test_dashboard(self):
        self.assertTrue((PROJECT_ROOT / "dashboard" / "app.py").exists())
    
    def test_config(self):
        self.assertTrue((PROJECT_ROOT / "config" / "settings.json").exists())
    
    def test_dataset_dirs(self):
        for split in ["train", "validation", "test"]:
            for cat in ["plastic", "organic", "paper", "metal"]:
                path = PROJECT_ROOT / "dataset" / split / cat
                self.assertTrue(path.exists(), f"Missing: dataset/{split}/{cat}")
    
    def test_requirements(self):
        self.assertTrue((PROJECT_ROOT / "requirements.txt").exists())


def run_tests():
    """Run all tests and report results."""
    print("=" * 70)
    print("  AI SMART WASTE SEGREGATION - TEST SUITE")
    print("=" * 70)
    
    # Run tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    test_classes = [
        TestConfig,
        TestProjectStructure,
        TestPreprocessing,
        TestCamera,
        TestESP32Controller,
        TestUltrasonicSensor,
        TestFillLevelMonitor,
        TestWasteClassifier,
        TestSortingLogic,
        TestModelCreation,
    ]
    
    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 70)
    print("  TEST SUMMARY")
    print("=" * 70)
    print(f"  Tests Run:    {result.testsRun}")
    print(f"  Passed:       {result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)}")
    print(f"  Failed:       {len(result.failures)}")
    print(f"  Errors:       {len(result.errors)}")
    print(f"  Skipped:      {len(result.skipped)}")
    print("=" * 70)
    
    print("\n  TEST STATUS:")
    print("  ✅ SOFTWARE TESTED:      Configuration, preprocessing, camera (sim),")
    print("                          ESP32 (sim), ultrasonic (sim), sorting logic,")
    print("                          model architecture, project structure")
    print("  🔄 HARDWARE SIMULATED:   Camera feed, ESP32 serial, servo control,")
    print("                          ultrasonic sensor readings")
    print("  ⬜ PHYSICALLY VERIFIED:  None (requires hardware connection)")
    print("=" * 70)
    
    return result


if __name__ == "__main__":
    run_tests()
