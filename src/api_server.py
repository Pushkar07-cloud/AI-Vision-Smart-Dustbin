"""
Production Edge AI Inference & Actuation Server
FastAPI Microservice for Autonomous Waste Classification
Runs MobileNetV2 locally on Apple Silicon MPS and dispatches commands over Wi-Fi / Serial.
"""

import sys
import os
import io
import json
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from PIL import Image
import uvicorn

# Project root path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.predict import WasteClassifier
from src.esp32_controller import ESP32Controller
from src.sorting_logic import SortingSystem

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("visionbin_api")

app = FastAPI(
    title="VisionBin — Production AI Waste Segregation API",
    description="Edge inference and actuation microservice for smart dustbin automation.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CONFIG_PATH = str(PROJECT_ROOT / "config" / "settings.json")
classifier = WasteClassifier(CONFIG_PATH)
esp32 = ESP32Controller(CONFIG_PATH)

@app.on_event("startup")
def startup_event():
    logger.info("Initializing Edge ML inference model...")
    success = classifier.load_model()
    if not success:
        logger.warning("Failed to load model on startup. Check models/waste_classifier.pth")
    else:
        logger.info(f"Model loaded successfully on {classifier.device}")
    esp32.connect()

@app.get("/health", tags=["Telemetry"])
def health_check():
    """System health check and peripheral status."""
    return {
        "status": "HEALTHY",
        "model_loaded": classifier.is_loaded(),
        "device": str(classifier.device),
        "esp32_connected": esp32.is_connected(),
        "esp32_connection_type": esp32.connection_type,
        "simulation_mode": esp32.simulation_mode,
        "classes": classifier.get_categories()
    }

class ClassificationResponse(BaseModel):
    category: str
    confidence: float
    status: str
    all_scores: dict
    threshold: float

@app.post("/api/v1/classify", response_model=ClassificationResponse, tags=["Inference"])
async def classify_image(file: UploadFile = File(...)):
    """
    Upload an image file (JPEG/PNG) to classify into:
    PLASTIC, ORGANIC, PAPER, METAL, or UNKNOWN (if confidence < threshold).
    """
    if not classifier.is_loaded():
        raise HTTPException(status_code=503, detail="ML Model not loaded on server")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)
        
        result = classifier.predict(image_np)
        return result
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")

@app.post("/api/v1/sort", tags=["Actuation"])
async def classify_and_sort(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    End-to-End Edge Action:
    1. Classifies the uploaded waste item
    2. If confidence >= 70%, commands the untethered ESP32 over Wi-Fi / Serial
    3. Returns real-time decision payload
    """
    if not classifier.is_loaded():
        raise HTTPException(status_code=503, detail="ML Model not loaded on server")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)
        
        result = classifier.predict(image_np)
        category = result["category"]
        
        actuation_status = "SKIPPED"
        if result["status"] == "ACCEPTED":
            if esp32.is_connected():
                # Trigger sort in background or synchronous
                success = esp32.sort_waste(category)
                actuation_status = "OK" if success else "FAILED"
            else:
                actuation_status = "ESP32_OFFLINE"

        return {
            "inference": result,
            "actuation_status": actuation_status,
            "servo_position": esp32.servo_positions.get(category, 90)
        }
    except Exception as e:
        logger.error(f"End-to-end sort failure: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/servo/move", tags=["Actuation"])
def move_servo_command(category: str = Query(..., description="Target category or position")):
    """Directly position the sorting chute via Wi-Fi / Serial."""
    response = esp32.send_command(category)
    return {
        "command": category,
        "response": response,
        "status": "OK" if response else "FAILED"
    }

if __name__ == "__main__":
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)
