#!/usr/bin/env python3
"""
Add Custom Images Script
Capture and add your own waste images to improve the model.

Usage:
  python scripts/add_custom_images.py --category plastic
  python scripts/add_custom_images.py --category organic --source /path/to/photos
  python scripts/add_custom_images.py --category metal --camera
"""

import os
import sys
import argparse
import shutil
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

DATASET_DIR = Path(__file__).parent.parent / "dataset"
VALID_CATEGORIES = ["plastic", "organic", "paper", "metal"]


def add_images_from_directory(source_dir: str, category: str, split: str = "train"):
    """Copy and preprocess images from a source directory."""
    source_path = Path(source_dir)
    if not source_path.exists():
        print(f"❌ Source directory not found: {source_dir}")
        return 0
    
    dest_dir = DATASET_DIR / split / category
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    # Find existing max index
    existing = list(dest_dir.glob(f"custom_{category}_*.jpg"))
    max_idx = 0
    for f in existing:
        try:
            idx = int(f.stem.split("_")[-1])
            max_idx = max(max_idx, idx)
        except ValueError:
            pass
    
    added = 0
    seen_hashes = set()
    
    # Get hashes of existing images to avoid duplicates
    for f in dest_dir.iterdir():
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            h = hashlib.md5(open(f, "rb").read(65536)).hexdigest()
            seen_hashes.add(h)
    
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    
    for img_file in sorted(source_path.rglob("*")):
        if img_file.suffix.lower() not in image_extensions:
            continue
        
        try:
            # Check for duplicates
            h = hashlib.md5(open(img_file, "rb").read(65536)).hexdigest()
            if h in seen_hashes:
                print(f"  Skipping duplicate: {img_file.name}")
                continue
            
            # Validate and process
            with Image.open(img_file) as img:
                img = img.convert("RGB")
                img = img.resize((224, 224), Image.LANCZOS)
                
                max_idx += 1
                dest_file = dest_dir / f"custom_{category}_{max_idx:04d}.jpg"
                img.save(str(dest_file), quality=90)
                
                seen_hashes.add(h)
                added += 1
                print(f"  ✅ Added: {img_file.name} -> {dest_file.name}")
                
        except Exception as e:
            print(f"  ⚠️ Skipped {img_file.name}: {e}")
    
    return added


def capture_from_camera(category: str, config_path: str = "config/settings.json"):
    """Capture images from the Android IP camera."""
    from src.camera import CameraManager
    import cv2
    
    cam = CameraManager(config_path)
    
    print(f"\n📷 Capture Mode for: {category.upper()}")
    print("=" * 50)
    print("Instructions:")
    print("  1. Place a waste item in front of the camera")
    print("  2. Press SPACE to capture")
    print("  3. Press 'q' to quit")
    print("  4. Press 's' to skip/discard last capture")
    print("=" * 50)
    
    if not cam.connect():
        print("❌ Camera connection failed!")
        print("   Update config/settings.json with your phone's IP")
        return 0
    
    dest_dir = DATASET_DIR / "train" / category
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    existing = list(dest_dir.glob(f"custom_{category}_*.jpg"))
    max_idx = max([int(f.stem.split("_")[-1]) for f in existing] + [0])
    
    captured = 0
    
    print("\n🎥 Camera feed active. Press SPACE to capture, 'q' to quit.\n")
    
    while True:
        frame = cam.capture_frame()
        if frame is None:
            continue
        
        # Display
        display = frame.copy()
        cv2.putText(display, f"Category: {category.upper()} | Captured: {captured}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, "SPACE=Capture  Q=Quit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow(f"Capture - {category}", display)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):
            max_idx += 1
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img = img.resize((224, 224), Image.LANCZOS)
            
            dest_file = dest_dir / f"custom_{category}_{max_idx:04d}.jpg"
            img.save(str(dest_file), quality=90)
            captured += 1
            print(f"  📸 Captured #{captured}: {dest_file.name}")
    
    cv2.destroyAllWindows()
    cam.disconnect()
    
    return captured


def main():
    parser = argparse.ArgumentParser(description="Add custom images to the dataset")
    parser.add_argument("--category", required=True, choices=VALID_CATEGORIES,
                       help="Waste category to add images to")
    parser.add_argument("--source", help="Source directory containing images")
    parser.add_argument("--camera", action="store_true",
                       help="Capture images from the Android IP camera")
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"],
                       help="Dataset split to add to (default: train)")
    
    args = parser.parse_args()
    
    print(f"\n🗑️ Adding images to category: {args.category.upper()}")
    print(f"   Split: {args.split}")
    
    if args.camera:
        count = capture_from_camera(args.category)
    elif args.source:
        count = add_images_from_directory(args.source, args.category, args.split)
    else:
        print("\n❌ Please specify either --source or --camera")
        print("\nExamples:")
        print(f"  python scripts/add_custom_images.py --category {args.category} --source ~/photos/waste")
        print(f"  python scripts/add_custom_images.py --category {args.category} --camera")
        return
    
    print(f"\n✅ Added {count} images to {args.category}/{args.split}")
    
    if count > 0:
        print("\n💡 After adding images, retrain the model:")
        print("   cd 'AI SMART WASTE SEGRIGATION'")
        print("   source venv/bin/activate")
        print("   python src/train.py")


if __name__ == "__main__":
    main()
