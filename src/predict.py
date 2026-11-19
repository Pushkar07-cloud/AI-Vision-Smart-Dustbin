"""
Prediction Module
Loads the trained model and classifies waste images.
"""

import os
import json
import logging
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

try:
    from src.preprocessing import get_inference_transforms
except ImportError:
    from preprocessing import get_inference_transforms

logger = logging.getLogger(__name__)


class WasteClassifier:
    """Loads a trained waste classification model and runs inference."""
    
    def __init__(self, config_path: str = "config/settings.json"):
        self.config = self._load_config(config_path)
        model_cfg = self.config["model"]
        
        self.model_path = model_cfg["path"]
        self.input_size = model_cfg["input_size"]
        self.confidence_threshold = model_cfg["confidence_threshold"]
        self.categories = model_cfg["categories"]
        
        self.model = None
        self.class_names = None
        self.device = self._get_device()
        self.transform = get_inference_transforms(self.input_size)
        self.loaded = False
    
    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r") as f:
            return json.load(f)
    
    def _get_device(self) -> torch.device:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    
    def load_model(self) -> bool:
        """Load the trained model from disk."""
        if not os.path.exists(self.model_path):
            logger.error(f"Model file not found: {self.model_path}")
            return False
        
        try:
            logger.info(f"Loading model from {self.model_path}...")
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            
            self.class_names = checkpoint["class_names"]
            num_classes = len(self.class_names)
            
            # Recreate model architecture
            model = models.mobilenet_v2(weights=None)
            num_features = model.classifier[1].in_features
            model.classifier = torch.nn.Sequential(
                torch.nn.Dropout(p=0.3),
                torch.nn.Linear(num_features, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=0.2),
                torch.nn.Linear(256, num_classes)
            )
            
            model.load_state_dict(checkpoint["model_state_dict"])
            model = model.to(self.device)
            model.eval()
            
            self.model = model
            self.loaded = True
            
            logger.info(f"Model loaded successfully on {self.device}")
            logger.info(f"Classes: {self.class_names}")
            logger.info(f"Best validation accuracy: {checkpoint.get('best_val_acc', 'N/A')}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def predict(self, image: np.ndarray) -> dict:
        """
        Classify a waste image.
        
        Args:
            image: RGB numpy array (H, W, 3)
        
        Returns:
            dict with keys:
                - category: predicted waste category (str)
                - confidence: confidence score (float, 0-1)
                - status: "ACCEPTED" or "REJECTED" based on threshold
                - all_scores: dict of category -> confidence
        """
        if not self.loaded:
            return {
                "category": "UNKNOWN",
                "confidence": 0.0,
                "status": "ERROR",
                "message": "Model not loaded",
                "all_scores": {}
            }
        
        try:
            # Convert numpy array to PIL Image
            pil_image = Image.fromarray(image)
            
            # Apply transforms
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)
            
            # Get prediction
            confidence, predicted_idx = torch.max(probabilities, 1)
            confidence = confidence.item()
            predicted_idx = predicted_idx.item()
            predicted_category = self.class_names[predicted_idx]
            
            # All scores
            all_scores = {}
            for i, name in enumerate(self.class_names):
                all_scores[name] = round(probabilities[0][i].item(), 4)
            
            # Determine status
            if confidence >= self.confidence_threshold:
                status = "ACCEPTED"
            else:
                status = "REJECTED"
                predicted_category = "UNKNOWN"
            
            result = {
                "category": predicted_category.upper(),
                "confidence": round(confidence, 4),
                "status": status,
                "all_scores": all_scores,
                "threshold": self.confidence_threshold
            }
            
            logger.info(f"Prediction: {result['category']} ({result['confidence']:.2%}) - {result['status']}")
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {
                "category": "UNKNOWN",
                "confidence": 0.0,
                "status": "ERROR",
                "message": str(e),
                "all_scores": {}
            }
    
    def predict_from_file(self, image_path: str) -> dict:
        """Classify an image from a file path."""
        try:
            image = Image.open(image_path).convert("RGB")
            image_np = np.array(image)
            return self.predict(image_np)
        except Exception as e:
            return {
                "category": "UNKNOWN",
                "confidence": 0.0,
                "status": "ERROR",
                "message": f"Failed to load image: {e}",
                "all_scores": {}
            }
    
    def is_loaded(self) -> bool:
        return self.loaded
    
    def get_categories(self) -> list:
        return self.class_names if self.class_names else self.categories


def test_prediction(image_path: str = None, config_path: str = "config/settings.json"):
    """Test prediction on a single image or generate a test."""
    classifier = WasteClassifier(config_path)
    
    if not classifier.load_model():
        print("❌ Failed to load model. Train the model first with: python src/train.py")
        return
    
    print(f"✅ Model loaded. Device: {classifier.device}")
    print(f"   Classes: {classifier.class_names}")
    
    if image_path and os.path.exists(image_path):
        result = classifier.predict_from_file(image_path)
        print(f"\nPrediction for: {image_path}")
        print(f"  Category:   {result['category']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Status:     {result['status']}")
        print(f"  All scores: {result['all_scores']}")
    else:
        # Test with a random image
        print("\nTesting with a random noise image (should give low confidence)...")
        random_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = classifier.predict(random_img)
        print(f"  Category:   {result['category']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Status:     {result['status']}")


if __name__ == "__main__":
    import sys
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    test_prediction(image_path)
