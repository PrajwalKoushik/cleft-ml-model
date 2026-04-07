"""
Test Script for Cleft Lip Detection
Updated to match train.py (MobileNetV2 + ImageNet normalization)
"""

import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# =========================================================================
# Configuration (MUST MATCH train.py)
# =========================================================================

data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"

# Try to use test folder, fallback to validation
test_dir = os.path.join(data_dir, "test")
if not os.path.exists(test_dir):
    print("⚠️ Test folder not found. Using validation set instead.")
    test_dir = os.path.join(data_dir, "valid")

# Model paths (must match train.py)
MODEL_SAVE_BEST = "cleft_lip_model_best.pth"
MODEL_SAVE_FINAL = "cleft_lip_model_final.pth"

# Parameters (MUST MATCH train.py)
BATCH_SIZE = 16
IMG_SIZE = 224

# ImageNet normalization (MUST MATCH train.py)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

# =========================================================================
# Data Loading with Correct Normalization
# =========================================================================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)  # ImageNet normalization
])

test_data = datasets.ImageFolder(test_dir, transform=transform)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
class_names = test_data.classes
NUM_CLASSES = len(class_names)

print(f"\n📊 Test Dataset Info:")
print(f"Classes: {class_names}")
print(f"Total test samples: {len(test_data)}")
for idx, class_name in enumerate(class_names):
    class_count = sum(1 for _, label in test_data.samples if label == idx)
    print(f"  - {class_name}: {class_count} samples")

# =========================================================================
# Load MobileNetV2 Model (MUST MATCH train.py)
# =========================================================================

print(f"\n🤖 Loading MobileNetV2 model...")
model = models.mobilenet_v2(weights=None)  # No pretrained weights, we'll load our own

# Recreate the same classifier structure as in train.py
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, NUM_CLASSES)
)

# Load trained weights
checkpoint = None
if os.path.exists(MODEL_SAVE_BEST):
    print(f"✅ Loading best model: {MODEL_SAVE_BEST}")
    checkpoint = torch.load(MODEL_SAVE_BEST, map_location=device)
elif os.path.exists(MODEL_SAVE_FINAL):
    print(f"✅ Loading final model: {MODEL_SAVE_FINAL}")
    checkpoint = torch.load(MODEL_SAVE_FINAL, map_location=device)
else:
    raise FileNotFoundError("❌ No trained model found! Please run train.py first.")

# Load model state
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

# Print model info
if 'best_acc' in checkpoint:
    print(f"📈 Model validation accuracy: {checkpoint['best_acc']:.4f}")
if 'epoch' in checkpoint:
    print(f"🔄 Trained for {checkpoint['epoch'] + 1} epochs")

# =========================================================================
# Evaluation
# =========================================================================

print(f"\n🧪 Running evaluation on {len(test_data)} samples...")

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    batch_count = 0
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        
        batch_count += 1
        if batch_count % 5 == 0:
            print(f"  Processed {batch_count * BATCH_SIZE}/{len(test_data)} samples...")

# =========================================================================
# Calculate Metrics
# =========================================================================

print("\n" + "="*60)
print("📊 CLASSIFICATION REPORT")
print("="*60)
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

# Overall accuracy
accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
print(f"\n🎯 Overall Accuracy: {accuracy:.4f}")

# Per-class accuracy
print(f"\n📋 Per-Class Accuracy:")
for idx, class_name in enumerate(class_names):
    class_mask = np.array(all_labels) == idx
    if class_mask.sum() > 0:
        class_acc = np.mean(np.array(all_preds)[class_mask] == np.array(all_labels)[class_mask])
        class_total = class_mask.sum()
        class_correct = (np.array(all_preds)[class_mask] == np.array(all_labels)[class_mask]).sum()
        print(f"  {class_name}: {class_acc:.4f} ({class_correct}/{class_total})")

# =========================================================================
# Confusion Matrix
# =========================================================================

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'})
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.title("Confusion Matrix - Cleft Lip Detection", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
print(f"\n💾 Confusion matrix saved as: confusion_matrix.png")
plt.show()

# =========================================================================
# Additional Analysis
# =========================================================================

print(f"\n" + "="*60)
print("🔍 DETAILED ANALYSIS")
print("="*60)

# Confusion matrix percentages
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
print("\nConfusion Matrix (Percentages):")
for i, class_name in enumerate(class_names):
    print(f"\n{class_name} (True):")
    for j, pred_class in enumerate(class_names):
        count = cm[i, j]
        percent = cm_percent[i, j]
        print(f"  → Predicted as {pred_class}: {count} ({percent:.1f}%)")

# Average confidence per class
print(f"\n📊 Average Prediction Confidence per Class:")
all_probs = np.array(all_probs)
for idx, class_name in enumerate(class_names):
    class_mask = np.array(all_labels) == idx
    if class_mask.sum() > 0:
        # Get probabilities for this class when it was the true label
        class_probs = all_probs[class_mask]
        # Get the max probability (confidence) for each prediction
        confidences = np.max(class_probs, axis=1)
        avg_confidence = np.mean(confidences)
        print(f"  {class_name}: {avg_confidence:.4f}")

print("\n✅ Evaluation completed!")
print("="*60)