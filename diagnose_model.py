"""
Diagnostic Script - Check your model and dataset
Run this before retraining
"""

import os
import torch
from pathlib import Path
from collections import Counter

print("="*60)
print("🔍 CLEFT LIP MODEL DIAGNOSTICS")
print("="*60)

# =========================================================================
# 1. Check Dataset Structure
# =========================================================================

data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"

print("\n📁 Dataset Structure Check:")
print(f"Data directory: {data_dir}")

if not os.path.exists(data_dir):
    print("❌ Data directory not found!")
else:
    print("✅ Data directory exists")
    
    for split in ['train', 'valid', 'test']:
        split_path = os.path.join(data_dir, split)
        if os.path.exists(split_path):
            print(f"\n  📂 {split.upper()} set:")
            
            for class_name in ['cleft', 'normal', 'not_ultrasound']:
                class_path = os.path.join(split_path, class_name)
                if os.path.exists(class_path):
                    count = len([f for f in os.listdir(class_path) 
                                if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                    print(f"    - {class_name}: {count} images")
                else:
                    print(f"    - {class_name}: ❌ Folder not found")
        else:
            print(f"  ⚠️ {split} folder not found")

# =========================================================================
# 2. Calculate Class Balance
# =========================================================================

print("\n📊 Class Balance Analysis:")
train_path = os.path.join(data_dir, 'train')
if os.path.exists(train_path):
    class_counts = {}
    total = 0
    
    for class_name in ['cleft', 'normal', 'not_ultrasound']:
        class_path = os.path.join(train_path, class_name)
        if os.path.exists(class_path):
            count = len([f for f in os.listdir(class_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            class_counts[class_name] = count
            total += count
    
    print(f"Total training images: {total}")
    for class_name, count in class_counts.items():
        percentage = (count / total * 100) if total > 0 else 0
        print(f"  {class_name}: {count} ({percentage:.1f}%)")
        
        if percentage < 20:
            print(f"    ⚠️ WARNING: Class '{class_name}' is underrepresented!")
        elif percentage > 50:
            print(f"    ⚠️ WARNING: Class '{class_name}' is overrepresented!")

# =========================================================================
# 3. Check Existing Models
# =========================================================================

print("\n🤖 Existing Models Check:")
model_files = ['cleft_lip_model_best.pth', 'cleft_lip_model_final.pth']

for model_file in model_files:
    if os.path.exists(model_file):
        size_mb = os.path.getsize(model_file) / (1024 * 1024)
        print(f"  ✅ {model_file} ({size_mb:.1f} MB)")
        
        try:
            checkpoint = torch.load(model_file, map_location='cpu', weights_only=False)
            if isinstance(checkpoint, dict):
                print(f"     Type: Dictionary checkpoint")
                if 'best_acc' in checkpoint:
                    print(f"     Best accuracy: {checkpoint['best_acc']:.4f}")
                if 'epoch' in checkpoint:
                    print(f"     Trained for: {checkpoint['epoch']} epochs")
                if 'class_names' in checkpoint:
                    print(f"     Classes: {checkpoint['class_names']}")
            else:
                print(f"     Type: State dict only")
        except Exception as e:
            print(f"     ⚠️ Could not load: {e}")
    else:
        print(f"  ❌ {model_file} not found")

# =========================================================================
# 4. System Information
# =========================================================================

print("\n💻 System Information:")
print(f"  PyTorch version: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
print(f"  Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
else:
    print(f"  CPU: Intel i3 (assumed)")
    print(f"  ⚠️ Training will be SLOW on CPU")

# =========================================================================
# 5. Recommendations
# =========================================================================

print("\n💡 Recommendations:")

# Check class balance
if os.path.exists(train_path):
    max_class = max(class_counts.values()) if class_counts else 0
    min_class = min(class_counts.values()) if class_counts else 0
    
    if max_class > 0 and min_class > 0:
        imbalance_ratio = max_class / min_class
        
        if imbalance_ratio > 3:
            print("  ⚠️ HIGH CLASS IMBALANCE DETECTED!")
            print("     Solution: Use the improved training script with WeightedRandomSampler")
        
        if total < 300:
            print("  ⚠️ SMALL DATASET!")
            print("     - Use strong data augmentation")
            print("     - Reduce epochs (10-15)")
            print("     - Use transfer learning (MobileNetV2)")
        
        if total > 1000:
            print("  ✅ Good dataset size")

print("\n📋 Next Steps:")
print("  1. If class imbalance > 3:1, use the improved training script")
print("  2. Replace your train.py with the CPU-optimized version")
print("  3. Replace predictor.py to fix normalization mismatch")
print("  4. Retrain the model (15-20 epochs should be enough)")
print("  5. Test with normal ultrasound images")

print("\n" + "="*60)
print("Diagnostic complete!")
print("="*60 + "\n")