"""
Main Application Entry Point
Launches the AI Smart Waste Sorting System.
"""

import sys
import os
import argparse
import logging

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="AI Smart Waste Sorting System")
    parser.add_argument("--mode", choices=["run", "train", "predict", "test-camera", 
                                            "test-esp32", "test-servo", "dashboard"],
                       default="run", help="Operating mode")
    parser.add_argument("--config", default="config/settings.json", help="Config file path")
    parser.add_argument("--image", help="Image path for prediction mode")
    parser.add_argument("--simulation", action="store_true", help="Force simulation mode")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("data/system.log", mode="a")
        ]
    )
    
    os.makedirs("data", exist_ok=True)
    
    if args.mode == "run":
        from sorting_logic import run_sorting_loop
        run_sorting_loop(args.config)
    
    elif args.mode == "train":
        from train import train_model
        import json
        with open(args.config) as f:
            config = json.load(f)
        model_cfg = config["model"]
        train_model(
            dataset_dir="dataset",
            model_save_path=model_cfg["path"],
            epochs=model_cfg["epochs"],
            batch_size=model_cfg["batch_size"],
            learning_rate=model_cfg["learning_rate"],
            input_size=model_cfg["input_size"],
        )
    
    elif args.mode == "predict":
        from predict import test_prediction
        test_prediction(args.image, args.config)
    
    elif args.mode == "test-camera":
        from camera import test_camera_connection
        test_camera_connection(args.config)
    
    elif args.mode == "test-esp32":
        from esp32_controller import test_esp32
        test_esp32(args.config)
    
    elif args.mode == "test-servo":
        from esp32_controller import ESP32Controller
        controller = ESP32Controller(args.config)
        if controller.connect():
            print("Manual Servo Test Mode")
            print("Commands: PLASTIC, ORGANIC, PAPER, METAL, HOME, STOP, quit")
            while True:
                cmd = input("\nCommand: ").strip().upper()
                if cmd in ("QUIT", "EXIT", "Q"):
                    break
                response = controller.send_command(cmd)
                print(f"Response: {response}")
            controller.disconnect()
    
    elif args.mode == "dashboard":
        print("Starting Streamlit Dashboard...")
        print("Run: streamlit run dashboard/app.py")
        os.system(f"cd '{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}' && "
                  f"source venv/bin/activate && streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
