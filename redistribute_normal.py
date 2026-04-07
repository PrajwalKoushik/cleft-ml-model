"""
Redistribute normal class images for better validation/test coverage
"""

import os
import shutil
import random

data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"

# Paths
train_normal = os.path.join(data_dir, 'train', 'normal')
valid_normal = os.path.join(data_dir, 'valid', 'normal')
test_normal = os.path.join(data_dir, 'test', 'normal')

# Get all normal images from train
train_images = [f for f in os.listdir(train_normal) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

print("="*60)
print("📊 REDISTRIBUTING NORMAL CLASS IMAGES")
print("="*60)

print(f"\nCurrent distribution:")
print(f"  Train: {len(train_images)} images")
print(f"  Valid: {len(os.listdir(valid_normal))} images")
print(f"  Test: {len(os.listdir(test_normal))} images")

# Target distribution: 70% train, 15% valid, 15% test
total = len(train_images) + len(os.listdir(valid_normal)) + len(os.listdir(test_normal))
target_valid = int(total * 0.15)  # ~44 images
target_test = int(total * 0.15)   # ~44 images

# We need to move from train
current_valid = len(os.listdir(valid_normal))
current_test = len(os.listdir(test_normal))

to_move_valid = max(0, target_valid - current_valid)
to_move_test = max(0, target_test - current_test)

print(f"\n📦 Moving images:")
print(f"  To valid: {to_move_valid} images")
print(f"  To test: {to_move_test} images")

# Shuffle and move
random.shuffle(train_images)

# Move to valid
moved_valid = 0
for img in train_images[:to_move_valid]:
    src = os.path.join(train_normal, img)
    dst = os.path.join(valid_normal, img)
    shutil.move(src, dst)
    moved_valid += 1

# Move to test
moved_test = 0
for img in train_images[to_move_valid:to_move_valid + to_move_test]:
    src = os.path.join(train_normal, img)
    dst = os.path.join(test_normal, img)
    shutil.move(src, dst)
    moved_test += 1

print(f"\n✅ Moved:")
print(f"  Valid: {moved_valid} images")
print(f"  Test: {moved_test} images")

# Final count
final_train = len([f for f in os.listdir(train_normal) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
final_valid = len([f for f in os.listdir(valid_normal) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
final_test = len([f for f in os.listdir(test_normal) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

print(f"\n📊 NEW distribution:")
print(f"  Train: {final_train} images ({final_train/total*100:.1f}%)")
print(f"  Valid: {final_valid} images ({final_valid/total*100:.1f}%)")
print(f"  Test: {final_test} images ({final_test/total*100:.1f}%)")
print(f"  Total: {total} images")

print("\n✅ Redistribution complete!")
print("="*60)
print("\nNext step: Retrain the model with:")
print("  python train.py")
print("="*60)
