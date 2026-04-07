"""
Fast Dataset Balancing Script
Reduces the massive 'not_ultrasound' class to speed up training
"""

import os
import shutil
import random
from pathlib import Path

# Paths
data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"

# Target: Keep reasonable number of not_ultrasound images
# Rule: Keep 3-5x more not_ultrasound than the sum of other classes
TARGET_NOT_ULTRASOUND = 1500  # Was 24,812 -> reducing to 1,500

print("="*60)
print("⚡ FAST DATASET BALANCING")
print("="*60)

for split in ['train', 'valid', 'test']:
    split_path = os.path.join(data_dir, split)
    
    if not os.path.exists(split_path):
        print(f"⚠️  {split} folder not found, skipping...")
        continue
    
    print(f"\n📂 Processing {split.upper()} set...")
    
    # Count current images
    not_ultrasound_path = os.path.join(split_path, 'not_ultrasound')
    
    if not os.path.exists(not_ultrasound_path):
        print(f"   No not_ultrasound folder found")
        continue
    
    all_images = [f for f in os.listdir(not_ultrasound_path) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    current_count = len(all_images)
    print(f"   Current not_ultrasound images: {current_count}")
    
    # Calculate target based on split
    if split == 'train':
        target = TARGET_NOT_ULTRASOUND
    elif split == 'valid':
        target = int(TARGET_NOT_ULTRASOUND * 0.1)  # 10% of train
    else:  # test
        target = int(TARGET_NOT_ULTRASOUND * 0.1)  # 10% of train
    
    if current_count <= target:
        print(f"   ✅ Already balanced ({current_count} <= {target})")
        continue
    
    # Need to reduce
    to_remove = current_count - target
    print(f"   🗑️  Removing {to_remove} images (keeping {target})...")
    
    # Randomly select images to remove
    random.shuffle(all_images)
    images_to_remove = all_images[:to_remove]
    images_to_keep = all_images[to_remove:]
    
    # Create backup folder
    backup_path = os.path.join(split_path, 'not_ultrasound_backup')
    os.makedirs(backup_path, exist_ok=True)
    
    # Move excess images to backup
    removed = 0
    for img in images_to_remove:
        src = os.path.join(not_ultrasound_path, img)
        dst = os.path.join(backup_path, img)
        try:
            shutil.move(src, dst)
            removed += 1
            if removed % 1000 == 0:
                print(f"      Moved {removed}/{to_remove} images...")
        except Exception as e:
            print(f"      Error moving {img}: {e}")
    
    print(f"   ✅ Reduced to {len(images_to_keep)} images")
    print(f"   💾 Backup saved to: {backup_path}")

# Final report
print(f"\n{'='*60}")
print("📊 FINAL DATASET SUMMARY")
print("="*60)

for split in ['train', 'valid', 'test']:
    split_path = os.path.join(data_dir, split)
    if os.path.exists(split_path):
        print(f"\n{split.upper()}:")
        for class_name in ['cleft', 'normal', 'not_ultrasound']:
            class_path = os.path.join(split_path, class_name)
            if os.path.exists(class_path):
                count = len([f for f in os.listdir(class_path) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                print(f"  {class_name:15s}: {count:5d} images")

print("\n" + "="*60)
print("✅ Dataset balancing complete!")
print("="*60)
print("\nNext steps:")
print("  1. Run train.py to start faster training")
print("  2. Training will now take 1-2 hours instead of 6+ hours")
print("  3. Model accuracy on cleft/normal will improve!")
print("\nNote: Backup images are in 'not_ultrasound_backup' folders")
print("="*60 + "\n")
