"""
Image Preprocessing Module
Handles image loading, cleaning, resizing, normalization, and augmentation.
"""

import os
import hashlib
import shutil
import logging
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
from PIL import Image
import torch
from torchvision import transforms, datasets

logger = logging.getLogger(__name__)

# Standard ImageNet normalization values (used by pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CATEGORIES = ["metal", "organic", "paper", "plastic"]


def get_train_transforms(input_size: int = 224) -> transforms.Compose:
    """Get training data transforms with augmentation."""
    return transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_val_transforms(input_size: int = 224) -> transforms.Compose:
    """Get validation/test data transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize(int(input_size * 1.14)),  # Resize to slightly larger
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_inference_transforms(input_size: int = 224) -> transforms.Compose:
    """Get transforms for single image inference with aspect-ratio preserving center crop."""
    return transforms.Compose([
        transforms.Resize(int(input_size * 1.14)),  # Resize to 256 for 224 target
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def is_valid_image(filepath: str) -> bool:
    """Check if a file is a valid, non-corrupted image."""
    try:
        with Image.open(filepath) as img:
            img.verify()
        # Re-open to actually load pixels (verify only checks headers)
        with Image.open(filepath) as img:
            img.load()
        return True
    except Exception:
        return False


def get_image_hash(filepath: str) -> str:
    """Get MD5 hash of an image file for duplicate detection."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()


def clean_dataset(dataset_dir: str) -> dict:
    """
    Clean a dataset directory:
    - Remove corrupted images
    - Remove duplicates
    - Report statistics
    """
    stats = {"total": 0, "corrupted": 0, "duplicates": 0, "valid": 0}
    seen_hashes = set()
    
    dataset_path = Path(dataset_dir)
    for category_dir in sorted(dataset_path.iterdir()):
        if not category_dir.is_dir():
            continue
        
        for img_file in category_dir.iterdir():
            if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}:
                continue
            
            stats["total"] += 1
            
            if not is_valid_image(str(img_file)):
                logger.warning(f"Removing corrupted image: {img_file}")
                img_file.unlink()
                stats["corrupted"] += 1
                continue
            
            img_hash = get_image_hash(str(img_file))
            if img_hash in seen_hashes:
                logger.warning(f"Removing duplicate image: {img_file}")
                img_file.unlink()
                stats["duplicates"] += 1
                continue
            
            seen_hashes.add(img_hash)
            stats["valid"] += 1
    
    logger.info(f"Dataset cleaning complete: {stats}")
    return stats


def create_data_loaders(
    dataset_dir: str,
    input_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, List[str]]:
    """
    Create PyTorch DataLoaders for train, validation, and test sets.
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_names)
    """
    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "validation")
    test_dir = os.path.join(dataset_dir, "test")
    
    # Create datasets with appropriate transforms
    train_dataset = datasets.ImageFolder(train_dir, transform=get_train_transforms(input_size))
    val_dataset = datasets.ImageFolder(val_dir, transform=get_val_transforms(input_size))
    test_dataset = datasets.ImageFolder(test_dir, transform=get_val_transforms(input_size))
    
    class_names = train_dataset.classes
    logger.info(f"Classes found: {class_names}")
    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader, class_names


def preprocess_single_image(image: np.ndarray, input_size: int = 224) -> torch.Tensor:
    """
    Preprocess a single image (numpy array, RGB) for model inference.
    Returns a tensor ready for the model (with batch dimension).
    """
    pil_image = Image.fromarray(image)
    transform = get_inference_transforms(input_size)
    tensor = transform(pil_image)
    return tensor.unsqueeze(0)  # Add batch dimension


def get_dataset_stats(dataset_dir: str) -> dict:
    """Get statistics about the dataset."""
    stats = {}
    dataset_path = Path(dataset_dir)
    
    for split in ["train", "validation", "test"]:
        split_dir = dataset_path / split
        if not split_dir.exists():
            continue
        split_stats = {}
        for category_dir in sorted(split_dir.iterdir()):
            if category_dir.is_dir():
                count = len([f for f in category_dir.iterdir() 
                           if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])
                split_stats[category_dir.name] = count
        stats[split] = split_stats
    
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    stats = get_dataset_stats("dataset")
    print("\nDataset Statistics:")
    for split, categories in stats.items():
        print(f"\n  {split}:")
        for cat, count in categories.items():
            print(f"    {cat}: {count} images")
