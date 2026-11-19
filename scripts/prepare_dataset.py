#!/usr/bin/env python3
"""
Dataset Preparation Script
Downloads TrashNet dataset and organizes it into our 4-category structure.
Also provides tools to add custom images.

TrashNet categories: cardboard, glass, metal, paper, plastic, trash
Our categories:     plastic, organic, paper, metal

Mapping:
  TrashNet 'plastic'   -> Our 'plastic'
  TrashNet 'metal'     -> Our 'metal'
  TrashNet 'paper'     -> Our 'paper'
  TrashNet 'cardboard' -> Our 'paper' (cardboard is a type of paper)
  TrashNet 'glass'     -> EXCLUDED (not in our 4 categories)
  TrashNet 'trash'     -> EXCLUDED (mixed/uncertain)
  
For 'organic' category: We generate synthetic training images and provide 
instructions for capturing real organic waste images with your phone.
"""

import os
import sys
import shutil
import random
import hashlib
import zipfile
import logging
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DOWNLOAD_DIR = PROJECT_ROOT / "data" / "downloads"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Category mapping from TrashNet to our categories
TRASHNET_MAPPING = {
    "plastic": "plastic",
    "metal": "metal",
    "paper": "paper",
    "cardboard": "paper",  # Cardboard -> Paper
    # "glass" -> EXCLUDED
    # "trash" -> EXCLUDED
}

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def download_file(url: str, dest_path: str, desc: str = "Downloading") -> bool:
    """Download a file with progress bar."""
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        
        with open(dest_path, "wb") as f:
            with tqdm(total=total_size, unit="iB", unit_scale=True, desc=desc) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        return True
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return False


def download_trashnet() -> Optional[Path]:
    """Download the TrashNet dataset from GitHub."""
    zip_path = DOWNLOAD_DIR / "trashnet.zip"
    extract_dir = DOWNLOAD_DIR / "trashnet"
    
    if extract_dir.exists() and any(extract_dir.rglob("*.jpg")):
        logger.info("TrashNet already downloaded")
        return extract_dir
    
    # Try GitHub download
    urls = [
        "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip",
        "https://github.com/garythung/trashnet/archive/refs/heads/master.zip",
    ]
    
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    for url in urls:
        logger.info(f"Downloading TrashNet from {url}...")
        if download_file(url, str(zip_path), "TrashNet"):
            try:
                logger.info("Extracting...")
                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(str(extract_dir))
                logger.info("TrashNet extracted successfully")
                return extract_dir
            except zipfile.BadZipFile:
                logger.warning(f"Bad zip file from {url}, trying next...")
                os.remove(zip_path)
                continue
    
    logger.error("Failed to download TrashNet from all sources")
    return None


def find_trashnet_images(extract_dir: Path) -> dict:
    """Find all TrashNet images organized by category."""
    categories = {}
    
    # TrashNet structure might vary - search recursively
    for img_file in extract_dir.rglob("*"):
        if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        
        # Get category from parent directory name
        category = img_file.parent.name.lower()
        if category in TRASHNET_MAPPING:
            mapped_category = TRASHNET_MAPPING[category]
            if mapped_category not in categories:
                categories[mapped_category] = []
            categories[mapped_category].append(img_file)
    
    return categories


def generate_organic_images(count: int = 150) -> list:
    """
    Generate synthetic organic waste training images.
    
    These are simple synthetic images to bootstrap the organic category.
    For best results, replace these with real photos of organic waste
    taken with your phone camera (see add_custom_images.py).
    
    The synthetic images use colors and textures typical of organic waste
    (browns, greens, yellows) to give the model basic color-based features.
    """
    logger.info(f"Generating {count} synthetic organic waste images...")
    
    organic_dir = DATASET_DIR / "all_organic"
    organic_dir.mkdir(parents=True, exist_ok=True)
    
    generated = []
    
    # Organic waste color palettes
    color_palettes = [
        # Banana peel colors
        [(200, 180, 50), (180, 160, 30), (150, 130, 20)],
        # Vegetable green
        [(50, 120, 30), (70, 140, 50), (40, 100, 20)],
        # Fruit red/orange
        [(180, 60, 30), (200, 80, 40), (160, 50, 20)],
        # Brown (compost/soil)
        [(100, 70, 40), (120, 85, 50), (80, 55, 30)],
        # Leaf green
        [(80, 150, 40), (60, 130, 30), (100, 170, 50)],
        # Rotten/dark
        [(60, 50, 30), (80, 60, 40), (50, 40, 25)],
        # Orange peel
        [(220, 140, 30), (200, 120, 20), (240, 160, 40)],
        # Apple red
        [(180, 40, 30), (200, 50, 35), (160, 30, 25)],
    ]
    
    for i in range(count):
        img_size = 224
        img = Image.new("RGB", (img_size, img_size))
        draw = ImageDraw.Draw(img)
        
        palette = random.choice(color_palettes)
        
        # Background - slight variation of main color
        base_color = palette[0]
        bg_color = tuple(max(0, min(255, c + random.randint(-30, 30))) for c in base_color)
        draw.rectangle([0, 0, img_size, img_size], fill=bg_color)
        
        # Add organic-looking shapes (irregular blobs)
        num_shapes = random.randint(3, 8)
        for _ in range(num_shapes):
            color = random.choice(palette)
            color = tuple(max(0, min(255, c + random.randint(-20, 20))) for c in color)
            
            cx = random.randint(20, img_size - 20)
            cy = random.randint(20, img_size - 20)
            rx = random.randint(15, 60)
            ry = random.randint(15, 60)
            
            draw.ellipse([cx-rx, cy-ry, cx+rx, cy+ry], fill=color)
        
        # Add texture/noise
        img_array = np.array(img)
        noise = np.random.randint(-15, 15, img_array.shape, dtype=np.int16)
        img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        
        # Slight blur for more natural look
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
        
        # Save
        img_path = organic_dir / f"synthetic_organic_{i:04d}.jpg"
        img.save(str(img_path), quality=90)
        generated.append(img_path)
    
    logger.info(f"Generated {len(generated)} synthetic organic images")
    return generated


def organize_dataset(trashnet_images: dict, organic_images: list):
    """
    Organize all images into train/validation/test splits.
    Ensures no data leakage between splits.
    """
    logger.info("Organizing dataset...")
    
    # Collect all images by category
    all_images = {}
    
    # TrashNet images
    for category, files in trashnet_images.items():
        if category not in all_images:
            all_images[category] = []
        all_images[category].extend(files)
    
    # Organic images
    if "organic" not in all_images:
        all_images["organic"] = []
    all_images["organic"].extend(organic_images)
    
    # Create dataset directories
    for split in ["train", "validation", "test"]:
        for category in ["plastic", "organic", "paper", "metal"]:
            (DATASET_DIR / split / category).mkdir(parents=True, exist_ok=True)
    
    # Split and copy images
    stats = {}
    for category, files in all_images.items():
        # Shuffle with fixed seed for reproducibility
        files = list(files)
        random.seed(42)
        random.shuffle(files)
        
        # Remove duplicates by hash
        seen_hashes = set()
        unique_files = []
        for f in files:
            try:
                h = hashlib.md5(open(f, "rb").read(65536)).hexdigest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    unique_files.append(f)
            except Exception:
                continue
        
        total = len(unique_files)
        train_end = int(total * TRAIN_RATIO)
        val_end = train_end + int(total * VAL_RATIO)
        
        splits = {
            "train": unique_files[:train_end],
            "validation": unique_files[train_end:val_end],
            "test": unique_files[val_end:]
        }
        
        cat_stats = {}
        for split, split_files in splits.items():
            dest_dir = DATASET_DIR / split / category
            for idx, src_file in enumerate(split_files):
                # Validate image before copying
                try:
                    with Image.open(src_file) as img:
                        img.verify()
                    
                    dest_file = dest_dir / f"{category}_{idx:04d}.jpg"
                    
                    # Resize and save
                    with Image.open(src_file) as img:
                        img = img.convert("RGB")
                        img = img.resize((224, 224), Image.LANCZOS)
                        img.save(str(dest_file), quality=90)
                        
                except Exception as e:
                    logger.warning(f"Skipping corrupted image {src_file}: {e}")
                    continue
            
            cat_stats[split] = len(split_files)
        
        stats[category] = cat_stats
    
    return stats


def print_stats(stats: dict):
    """Print dataset statistics."""
    print("\n" + "=" * 60)
    print("  DATASET STATISTICS")
    print("=" * 60)
    
    total_all = 0
    for category, splits in sorted(stats.items()):
        total_cat = sum(splits.values())
        total_all += total_cat
        print(f"\n  {category.upper()}: {total_cat} total")
        for split, count in splits.items():
            print(f"    {split}: {count}")
    
    print(f"\n  TOTAL: {total_all} images")
    print("=" * 60)


def prepare_dataset():
    """Main dataset preparation pipeline."""
    print("=" * 60)
    print("  DATASET PREPARATION")
    print("=" * 60)
    
    # Step 1: Download TrashNet
    print("\n📥 Step 1: Downloading TrashNet dataset...")
    trashnet_dir = download_trashnet()
    
    trashnet_images = {}
    if trashnet_dir:
        trashnet_images = find_trashnet_images(trashnet_dir)
        print(f"   Found categories: {list(trashnet_images.keys())}")
        for cat, files in trashnet_images.items():
            print(f"     {cat}: {len(files)} images")
    else:
        print("   ⚠️ TrashNet download failed. Creating minimal dataset with synthetic images.")
        # Create minimal synthetic data for all categories if download fails
        for cat in ["plastic", "paper", "metal"]:
            trashnet_images[cat] = []
    
    # Step 2: Generate organic images
    print("\n🌿 Step 2: Generating organic waste images...")
    organic_images = generate_organic_images(150)
    
    # If TrashNet download failed, generate synthetic for other categories too
    if not trashnet_images.get("plastic"):
        print("\n🔧 Generating synthetic images for all categories (TrashNet unavailable)...")
        for cat, colors in [
            ("plastic", [(30, 100, 200), (50, 120, 220), (20, 80, 180)]),
            ("paper", [(220, 220, 210), (200, 200, 190), (240, 235, 220)]),
            ("metal", [(160, 160, 170), (180, 180, 185), (140, 140, 150)]),
        ]:
            cat_dir = DATASET_DIR / f"all_{cat}"
            cat_dir.mkdir(parents=True, exist_ok=True)
            generated = []
            for i in range(120):
                img = Image.new("RGB", (224, 224))
                draw = ImageDraw.Draw(img)
                color = random.choice(colors)
                color = tuple(max(0, min(255, c + random.randint(-30, 30))) for c in color)
                draw.rectangle([0, 0, 224, 224], fill=color)
                # Add shapes
                for _ in range(random.randint(2, 6)):
                    c2 = tuple(max(0, min(255, c + random.randint(-40, 40))) for c in color)
                    x1, y1 = random.randint(0, 180), random.randint(0, 180)
                    x2, y2 = x1 + random.randint(20, 80), y1 + random.randint(20, 80)
                    if cat == "metal":
                        draw.ellipse([x1, y1, x2, y2], fill=c2)
                    else:
                        draw.rectangle([x1, y1, x2, y2], fill=c2)
                
                img_array = np.array(img)
                noise = np.random.randint(-10, 10, img_array.shape, dtype=np.int16)
                img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                img = Image.fromarray(img_array)
                
                path = cat_dir / f"synthetic_{cat}_{i:04d}.jpg"
                img.save(str(path), quality=90)
                generated.append(path)
            trashnet_images[cat] = generated
    
    # Step 3: Organize into train/val/test splits
    print("\n📂 Step 3: Organizing dataset into splits...")
    stats = organize_dataset(trashnet_images, organic_images)
    
    # Step 4: Print results
    print_stats(stats)
    
    # Step 5: Save dataset info
    info = {
        "categories": ["metal", "organic", "paper", "plastic"],
        "splits": stats,
        "notes": {
            "organic": "Contains synthetic images. Replace with real photos for better accuracy.",
            "paper": "Includes cardboard images from TrashNet.",
            "plastic": "From TrashNet plastic category.",
            "metal": "From TrashNet metal category.",
        }
    }
    
    import json
    info_path = DATASET_DIR / "dataset_info.json"
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2, default=str)
    
    print(f"\n✅ Dataset prepared at: {DATASET_DIR}")
    print(f"   Dataset info saved to: {info_path}")
    
    print("\n" + "=" * 60)
    print("  ⚠️  IMPORTANT NOTES")
    print("=" * 60)
    print("  1. The 'organic' category uses SYNTHETIC images.")
    print("     For better accuracy, add real photos using:")
    print("     python scripts/add_custom_images.py --category organic")
    print()
    print("  2. If TrashNet download failed, ALL categories use")
    print("     synthetic images. The model will have LIMITED accuracy.")
    print("     Add real photos of each waste type for best results.")
    print("=" * 60)
    
    return stats


if __name__ == "__main__":
    prepare_dataset()
