"""
Advanced Testing Script with Detailed Metrics
Includes precision, recall, F1-score, ROC curves, and more
"""

import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    f1_score, precision_score, recall_score,
    roc_curve, auc, roc_auc_score
)
import numpy as np

# =========================================================================
# Configuration
# =========================================================================

data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"

# Try to use test folder, fallback to validation
test_dir = os.path.join(data_dir, "test")
if not os.path.exists(test_dir):
    print("⚠️ Test folder not found. Using validation set instead.")
    test_dir = os.path.join(data_dir, "valid")

MODEL_SAVE_BEST = "cleft_lip_model_best.pth"
MODEL_SAVE_FINAL = "cleft_lip_model_final.pth"

BATCH_SIZE = 16
IMG_SIZE = 224

# ImageNet normalization (MUST MATCH training)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

# =========================================================================
# Data Loading
# =========================================================================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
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
# Load Model
# =========================================================================

print(f"\n🤖 Loading MobileNetV2 model...")
model = models.mobilenet_v2(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, NUM_CLASSES)
)

# Load trained weights
checkpoint = None
if os.path.exists(MODEL_SAVE_BEST):
    print(f"✅ Loading best model: {MODEL_SAVE_BEST}")
    checkpoint = torch.load(MODEL_SAVE_BEST, map_location=device, weights_only=False)
elif os.path.exists(MODEL_SAVE_FINAL):
    print(f"✅ Loading final model: {MODEL_SAVE_FINAL}")
    checkpoint = torch.load(MODEL_SAVE_FINAL, map_location=device, weights_only=False)
else:
    raise FileNotFoundError("❌ No trained model found! Please run train.py first.")

model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

# Print model info
if 'best_acc' in checkpoint:
    print(f"📈 Model validation accuracy: {checkpoint['best_acc']:.4f}")
if 'best_f1' in checkpoint:
    print(f"📈 Model validation F1: {checkpoint['best_f1']:.4f}")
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

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# =========================================================================
# Calculate Advanced Metrics
# =========================================================================

print("\n" + "="*70)
print("📊 DETAILED CLASSIFICATION REPORT")
print("="*70)
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

# Overall metrics
accuracy = np.mean(all_preds == all_labels)
f1 = f1_score(all_labels, all_preds, average='weighted')
precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)

print(f"\n🎯 OVERALL METRICS:")
print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")

# Per-class metrics
print(f"\n📋 PER-CLASS DETAILED METRICS:")
for idx, class_name in enumerate(class_names):
    class_mask = all_labels == idx
    if class_mask.sum() > 0:
        class_acc = np.mean(all_preds[class_mask] == all_labels[class_mask])
        class_total = class_mask.sum()
        class_correct = (all_preds[class_mask] == all_labels[class_mask]).sum()
        
        # Per-class precision, recall, F1
        class_precision = precision_score(all_labels, all_preds, labels=[idx], average='micro', zero_division=0)
        class_recall = recall_score(all_labels, all_preds, labels=[idx], average='micro', zero_division=0)
        class_f1 = f1_score(all_labels, all_preds, labels=[idx], average='micro', zero_division=0)
        
        print(f"\n  {class_name}:")
        print(f"    Accuracy:  {class_acc:.4f} ({class_correct}/{class_total})")
        print(f"    Precision: {class_precision:.4f}")
        print(f"    Recall:    {class_recall:.4f}")
        print(f"    F1-Score:  {class_f1:.4f}")
        
        # Average confidence for this class
        class_probs = all_probs[class_mask]
        avg_confidence = np.max(class_probs, axis=1).mean()
        print(f"    Avg Confidence: {avg_confidence:.4f}")

# =========================================================================
# Confusion Matrix
# =========================================================================

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'})
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.title("Confusion Matrix - Cleft Lip Detection", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
print(f"\n💾 Confusion matrix saved as: confusion_matrix.png")

# =========================================================================
# Confusion Matrix Analysis
# =========================================================================

print(f"\n" + "="*70)
print("🔍 CONFUSION MATRIX ANALYSIS")
print("="*70)

cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
print("\nConfusion Matrix (Percentages):")
for i, class_name in enumerate(class_names):
    print(f"\n{class_name} (True Label):")
    for j, pred_class in enumerate(class_names):
        count = cm[i, j]
        percent = cm_percent[i, j]
        if i == j:
            print(f"  ✅ Correctly predicted as {pred_class}: {count} ({percent:.1f}%)")
        else:
            print(f"  ❌ Incorrectly predicted as {pred_class}: {count} ({percent:.1f}%)")

# =========================================================================
# Confidence Analysis
# =========================================================================

print(f"\n" + "="*70)
print("📊 CONFIDENCE ANALYSIS")
print("="*70)

# Overall confidence distribution
all_confidences = np.max(all_probs, axis=1)
print(f"\nOverall Confidence Statistics:")
print(f"  Mean:   {np.mean(all_confidences):.4f}")
print(f"  Median: {np.median(all_confidences):.4f}")
print(f"  Std:    {np.std(all_confidences):.4f}")
print(f"  Min:    {np.min(all_confidences):.4f}")
print(f"  Max:    {np.max(all_confidences):.4f}")

# Confidence for correct vs incorrect predictions
correct_mask = all_preds == all_labels
correct_confidences = all_confidences[correct_mask]
incorrect_confidences = all_confidences[~correct_mask]

print(f"\nCorrect Predictions:")
print(f"  Count: {len(correct_confidences)}")
print(f"  Mean Confidence: {np.mean(correct_confidences):.4f}")

print(f"\nIncorrect Predictions:")
print(f"  Count: {len(incorrect_confidences)}")
if len(incorrect_confidences) > 0:
    print(f"  Mean Confidence: {np.mean(incorrect_confidences):.4f}")

# =========================================================================
# ROC Curve (for binary classification scenarios)
# =========================================================================

if NUM_CLASSES == 2:
    print(f"\n" + "="*70)
    print("📈 ROC CURVE ANALYSIS")
    print("="*70)
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    
    print(f"\nAUC-ROC Score: {roc_auc:.4f}")
    
    # Plot ROC curve
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Cleft Lip Detection')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=300)
    print(f"💾 ROC curve saved as: roc_curve.png")

# =========================================================================
# Summary and Recommendations
# =========================================================================

print(f"\n" + "="*70)
print("💡 SUMMARY & RECOMMENDATIONS")
print("="*70)

if accuracy >= 0.95:
    print("✅ EXCELLENT model performance (≥95% accuracy)")
elif accuracy >= 0.90:
    print("✅ VERY GOOD model performance (≥90% accuracy)")
elif accuracy >= 0.85:
    print("✅ GOOD model performance (≥85% accuracy)")
elif accuracy >= 0.80:
    print("⚠️  FAIR model performance (≥80% accuracy)")
else:
    print("❌ POOR model performance (<80% accuracy)")
    print("\n📋 Recommended actions:")
    print("  1. Collect more training data, especially for underperforming classes")
    print("  2. Try advanced techniques: Focal Loss, Mixup, TTA")
    print("  3. Check data quality and labeling accuracy")
    print("  4. Consider using ensemble methods")

# Check for class imbalance issues
cm_diag = np.diag(cm)
cm_sum = cm.sum(axis=1)
class_accuracies = cm_diag / cm_sum

if np.std(class_accuracies) > 0.15:
    print("\n⚠️  WARNING: Significant class imbalance detected!")
    print("   Per-class accuracy varies significantly.")
    print("   Consider:")
    print("   - Using weighted loss functions")
    print("   - Oversampling minority classes")
    print("   - Focal loss for hard examples")

# Check confidence calibration
if len(incorrect_confidences) > 0:
    confidence_gap = np.mean(correct_confidences) - np.mean(incorrect_confidences)
    if confidence_gap < 0.1:
        print("\n⚠️  WARNING: Poor confidence calibration!")
        print("   Model is overconfident on incorrect predictions.")
        print("   Consider using temperature scaling or label smoothing.")

print("\n✅ Evaluation completed!")
print("="*70)

plt.show()
