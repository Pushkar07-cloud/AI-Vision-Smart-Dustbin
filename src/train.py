"""
Model Training Module
Transfer learning with MobileNetV2 for waste classification.
"""

import os
import sys
import json
import time
import logging
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import models
from tqdm import tqdm

from preprocessing import create_data_loaders, get_dataset_stats

logger = logging.getLogger(__name__)

CATEGORIES = ["metal", "organic", "paper", "plastic"]


def get_device() -> torch.device:
    """Get the best available device for training."""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple Silicon MPS (Metal Performance Shaders)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Using NVIDIA CUDA GPU")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    return device


def create_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """
    Create a MobileNetV2 model with transfer learning.
    
    The pretrained model was trained on ImageNet (1000 classes).
    We replace the final classifier layer with our 4-class classifier.
    We freeze most layers and only train the classifier + last few layers.
    """
    logger.info("Loading pretrained MobileNetV2...")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
    
    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze the last few layers for fine-tuning
    # MobileNetV2 features are in model.features (19 blocks)
    # Unfreeze last 4 blocks for better adaptation
    for i in range(15, 19):
        for param in model.features[i].parameters():
            param.requires_grad = True
    
    # Replace classifier head
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )
    
    # Classifier is trainable by default (new layers)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    
    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train the model for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def train_model(
    dataset_dir: str = "dataset",
    model_save_path: str = "models/waste_classifier.pth",
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    input_size: int = 224
):
    """
    Complete training pipeline.
    """
    print("=" * 60)
    print("  WASTE CLASSIFIER - MODEL TRAINING")
    print("=" * 60)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    
    # Check dataset
    stats = get_dataset_stats(dataset_dir)
    print("\nDataset Statistics:")
    for split, categories in stats.items():
        print(f"  {split}:")
        for cat, count in categories.items():
            print(f"    {cat}: {count} images")
    
    # Verify minimum images
    train_stats = stats.get("train", {})
    for cat in CATEGORIES:
        count = train_stats.get(cat, 0)
        if count < 10:
            print(f"\n⚠️  WARNING: '{cat}' has only {count} training images. Results may be poor.")
    
    # Device
    device = get_device()
    print(f"\nDevice: {device}")
    
    # Data loaders
    print("\nLoading dataset...")
    train_loader, val_loader, test_loader, class_names = create_data_loaders(
        dataset_dir, input_size=input_size, batch_size=batch_size, num_workers=0
    )
    print(f"Classes: {class_names}")
    
    # Create model
    model = create_model(num_classes=len(class_names))
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    
    # Only optimize trainable parameters
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=1e-4
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training history
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }
    
    best_val_acc = 0.0
    best_model_weights = None
    patience = 5
    patience_counter = 0
    
    print(f"\nTraining for {epochs} epochs...")
    print("-" * 60)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Step scheduler
        scheduler.step()
        
        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        
        epoch_time = time.time() - epoch_start
        
        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"Time: {epoch_time:.1f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.1f}s")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    # Load best weights
    if best_model_weights:
        model.load_state_dict(best_model_weights)
    
    # Save model
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    save_data = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "input_size": input_size,
        "model_name": "mobilenet_v2",
        "best_val_acc": best_val_acc,
        "epochs_trained": len(history["train_loss"]),
        "training_history": history,
    }
    torch.save(save_data, model_save_path)
    print(f"\n✅ Model saved to {model_save_path}")
    
    # Test evaluation
    print("\n" + "=" * 60)
    print("  TEST SET EVALUATION")
    print("=" * 60)
    
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Detailed classification report
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(cm)
    
    # Plot and save confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.close()
    print("\n✅ Confusion matrix saved to models/confusion_matrix.png")
    
    # Plot training history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Validation")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    
    ax2.plot(history["train_acc"], label="Train")
    ax2.plot(history["val_acc"], label="Validation")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("models/training_history.png", dpi=150)
    plt.close()
    print("✅ Training history plot saved to models/training_history.png")
    
    return {
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "best_val_accuracy": best_val_acc,
        "class_names": class_names,
        "training_time_seconds": total_time,
        "epochs_trained": len(history["train_loss"]),
    }


if __name__ == "__main__":
    config_path = "config/settings.json"
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
        model_cfg = config["model"]
        results = train_model(
            dataset_dir="dataset",
            model_save_path=model_cfg["path"],
            epochs=model_cfg["epochs"],
            batch_size=model_cfg["batch_size"],
            learning_rate=model_cfg["learning_rate"],
            input_size=model_cfg["input_size"],
        )
    else:
        results = train_model()
    
    print("\n" + "=" * 60)
    print("  TRAINING SUMMARY")
    print("=" * 60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
