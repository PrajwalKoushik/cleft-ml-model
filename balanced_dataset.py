"""
Dataset Balancing Script for Cleft Lip Detection
Undersamples the majority class (not_ultrasound) to balance dataset
"""

import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# =========================================================================
# CONFIGURATION - MODIFY THESE
# =========================================================================

SOURCE_DIR = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"
OUTPUT_DIR = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\balanced_data"

# How many times more "not_ultrasound" images than medical images?
# BALANCE_RATIO = 1.0 means equal amounts (200 cleft+normal = 200 not_ultrasound)
# BALANCE_RATIO = 2.0 means 2x more not_ultrasound (200 cleft+normal = 400 not_ultrasound)
BALANCE_RATIO = 2.0  # RECOMMENDED for your case

# Train/validation split
TRAIN_RATIO = 0.80  # 80% train, 20% validation

RANDOM_SEED = 42

# =========================================================================
# FUNCTIONS
# =========================================================================

def get_image_files(folder):
    """Get all image files from a folder"""
    if not os.path.exists(folder):
        return []
    
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    files = []
    
    for ext in extensions:
        files.extend(Path(folder).glob(f'*{ext}'))
        files.extend(Path(folder).glob(f'*{ext.upper()}'))
    
    return files


def balance_dataset():
    """Main function to balance the dataset"""
    
    random.seed(RANDOM_SEED)
    
    print("\n" + "="*70)
    print("⚖️  DATASET BALANCING TOOL")
    print("="*70)
    
    # Step 1: Collect all images
    print("\n📊 Step 1: Analyzing current dataset...")
    all_images = defaultdict(list)
    
    for split in ['train', 'valid']:
        split_path = os.path.join(SOURCE_DIR, split)
        if not os.path.exists(split_path):
            print(f"⚠️  Warning: {split} folder not found at {split_path}")
            continue
        
        for class_name in os.listdir(split_path):
            class_path = os.path.join(split_path, class_name)
            if not os.path.isdir(class_path):
                continue
            
            images = get_image_files(class_path)
            all_images[class_name].extend(images)
    
    # Step 2: Display current distribution
    print("\n📋 Current Dataset Distribution:")
    total = sum(len(imgs) for imgs in all_images.values())
    for class_name, images in sorted(all_images.items()):
        percentage = (len(images) / total * 100) if total > 0 else 0
        print(f"  {class_name:20s}: {len(images):5d} images ({percentage:5.1f}%)")
    print(f"  {'TOTAL':20s}: {total:5d} images")
    
    # Step 3: Calculate target distribution
    print(f"\n🎯 Step 2: Balancing with ratio {BALANCE_RATIO}...")
    
    # Get medical class counts (cleft + normal)
    medical_classes = [k for k in all_images.keys() if k != 'not_ultrasound']
    total_medical = sum(len(all_images[c]) for c in medical_classes)
    
    # Calculate target for not_ultrasound
    target_not_ultrasound = int(total_medical * BALANCE_RATIO)
    
    print(f"\n📐 Balancing Strategy:")
    print(f"  Medical images (cleft + normal): {total_medical}")
    print(f"  Target not_ultrasound images: {target_not_ultrasound} ({BALANCE_RATIO}x)")
    
    # Step 4: Undersample not_ultrasound
    if 'not_ultrasound' in all_images:
        original_count = len(all_images['not_ultrasound'])
        if original_count > target_not_ultrasound:
            print(f"  ✂️  Undersampling not_ultrasound: {original_count} → {target_not_ultrasound}")
            all_images['not_ultrasound'] = random.sample(
                all_images['not_ultrasound'],
                target_not_ultrasound
            )
        else:
            print(f"  ⚠️  Not enough not_ultrasound images ({original_count} < {target_not_ultrasound})")
            print(f"     Using all {original_count} images")
    
    # Step 5: Show new distribution
    print(f"\n✅ Balanced Dataset Distribution:")
    total_balanced = sum(len(imgs) for imgs in all_images.values())
    for class_name, images in sorted(all_images.items()):
        percentage = (len(images) / total_balanced * 100) if total_balanced > 0 else 0
        print(f"  {class_name:20s}: {len(images):5d} images ({percentage:5.1f}%)")
    print(f"  {'TOTAL':20s}: {total_balanced:5d} images")
    
    # Step 6: Create output directory
    print(f"\n📁 Step 3: Creating balanced dataset...")
    
    if os.path.exists(OUTPUT_DIR):
        print(f"⚠️  Output directory exists: {OUTPUT_DIR}")
        response = input("❓ Delete and recreate? (yes/no): ")
        if response.lower() != 'yes':
            print("❌ Aborted.")
            return
        shutil.rmtree(OUTPUT_DIR)
    
    # Step 7: Split and copy images
    print(f"\n📦 Step 4: Splitting into train/validation ({TRAIN_RATIO*100:.0f}/{(1-TRAIN_RATIO)*100:.0f})...")
    
    train_counts = defaultdict(int)
    val_counts = defaultdict(int)
    
    for class_name, images in all_images.items():
        # Shuffle images
        random.shuffle(images)
        
        # Split
        split_idx = int(len(images) * TRAIN_RATIO)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # Create directories
        train_dir = os.path.join(OUTPUT_DIR, 'train', class_name)
        val_dir = os.path.join(OUTPUT_DIR, 'valid', class_name)
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        
        # Copy train images
        for img in train_images:
            shutil.copy2(img, train_dir)
            train_counts[class_name] += 1
        
        # Copy validation images
        for img in val_images:
            shutil.copy2(img, val_dir)
            val_counts[class_name] += 1
        
        print(f"  ✅ {class_name:20s}: {len(train_images)} train, {len(val_images)} valid")
    
    # Step 8: Final summary
    print("\n" + "="*70)
    print("✅ BALANCING COMPLETE!")
    print("="*70)
    print(f"\n📂 Balanced dataset location: {OUTPUT_DIR}")
    
    print(f"\n📊 Final Statistics:")
    print(f"\n  TRAINING SET ({sum(train_counts.values())} images):")
    for class_name, count in sorted(train_counts.items()):
        print(f"    {class_name:20s}: {count} images")
    
    print(f"\n  VALIDATION SET ({sum(val_counts.values())} images):")
    for class_name, count in sorted(val_counts.items()):
        print(f"    {class_name:20s}: {count} images")
    
    print("\n" + "="*70)
    print("🎯 NEXT STEPS:")
    print("="*70)
    print(f"1. Update train.py to use new data directory:")
    print(f'   data_dir = r"{OUTPUT_DIR}"')
    print(f"\n2. Delete old model files:")
    print(f"   - cleft_lip_model_best.pth")
    print(f"   - cleft_lip_model_final.pth")
    print(f"\n3. Run training:")
    print(f"   python train.py")
    print(f"\n4. Expected results:")
    print(f"   - Validation accuracy: 70-85%")
    print(f"   - Cleft accuracy: 70-85% (much better!)")
    print(f"   - Normal accuracy: 70-85% (much better!)")
    print(f"   - Not ultrasound: 75-90%")
    print("="*70 + "\n")


# =========================================================================
# MAIN
# =========================================================================

if __name__ == '__main__':
    try:
        balance_dataset()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()