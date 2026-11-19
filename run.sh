#!/bin/bash
# Run the AI Smart Waste Segregation System
# Usage:
#   ./run.sh                  - Start the sorting system
#   ./run.sh dashboard        - Start the Streamlit dashboard
#   ./run.sh train            - Train the ML model
#   ./run.sh test             - Run tests
#   ./run.sh test-esp32       - Test ESP32 connection
#   ./run.sh test-camera      - Test camera connection
#   ./run.sh predict <image>  - Classify a single image

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# Activate venv
source venv/bin/activate

MODE="${1:-dashboard}"

case "$MODE" in
    dashboard)
        echo "🗑️ Starting AI Smart Dustbin Dashboard..."
        streamlit run dashboard/app.py
        ;;
    api)
        echo "🚀 Starting Production FastAPI Edge Microservice on port 8000..."
        uvicorn src.api_server:app --host 0.0.0.0 --port 8000
        ;;
    train)
        echo "🧠 Training waste classification model..."
        python src/train.py
        ;;
    test)
        echo "🧪 Running test suite..."
        python tests/test_all.py
        ;;
    test-esp32)
        echo "🔌 Testing ESP32 connection..."
        python src/main.py --mode test-esp32
        ;;
    test-camera)
        echo "📷 Testing camera connection..."
        python src/main.py --mode test-camera
        ;;
    test-servo)
        echo "🔧 Manual servo test..."
        python src/main.py --mode test-servo
        ;;
    predict)
        if [ -n "$2" ]; then
            echo "🔍 Classifying image: $2"
            python src/main.py --mode predict --image "$2"
        else
            echo "Usage: ./run.sh predict <image_path>"
        fi
        ;;
    run)
        echo "🗑️ Starting sorting system (CLI mode)..."
        python src/main.py --mode run
        ;;
    prepare-dataset)
        echo "📊 Preparing dataset..."
        python scripts/prepare_dataset.py
        ;;
    add-images)
        shift
        echo "📸 Adding custom images..."
        python scripts/add_custom_images.py "$@"
        ;;
    *)
        echo "Usage: ./run.sh [dashboard|train|test|test-esp32|test-camera|test-servo|predict|run|prepare-dataset|add-images]"
        ;;
esac
