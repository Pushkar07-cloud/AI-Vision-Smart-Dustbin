#!/bin/bash
# Setup script for AI Smart Waste Segregation Dustbin
# Run this once to set up the project

set -e

echo "=============================================="
echo "  AI Smart Waste Segregation Dustbin - Setup"
echo "=============================================="

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# Create virtual environment
echo ""
echo "📦 Setting up Python virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "   Created venv"
else
    echo "   venv already exists"
fi

# Activate venv
source venv/bin/activate

# Install dependencies
echo ""
echo "📥 Installing Python dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "   Dependencies installed"

# Create directories
echo ""
echo "📁 Creating project directories..."
mkdir -p dataset/{train,validation,test}/{plastic,organic,paper,metal}
mkdir -p models data docs scripts

# Prepare dataset
echo ""
echo "📊 Preparing dataset..."
python scripts/prepare_dataset.py

# Run tests
echo ""
echo "🧪 Running tests..."
python tests/test_all.py

echo ""
echo "=============================================="
echo "  Setup Complete!"
echo "=============================================="
echo ""
echo "  Next steps:"
echo "  1. Train the model:    source venv/bin/activate && python src/train.py"
echo "  2. Start dashboard:    source venv/bin/activate && streamlit run dashboard/app.py"
echo "  3. Test ESP32:         source venv/bin/activate && python src/main.py --mode test-esp32"
echo ""
