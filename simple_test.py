"""
Simple Test Script to Check for Overfitting
"""

import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn
import os

# Configuration
data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"
test_dir = os.path.join(data_dir, "test")
if not os.path.exists(test_dir):
    print("⚠️ Test folder not found. Using validation set instead.")
    test_dir = os.path.join(data_dir, "valid")

MODEL_SAVE_BEST = "cleft_lip_model_best.pth"
IMG_SIZE = 224
BATCH_SIZE = 16

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cpu")
print(f"🖥️ Using device: {device}")

# Data loading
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

# Load model
print(f"\n🤖 Loading MobileNetV2 model...")
model = models.mobilenet_v2(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, NUM_CLASSES)
)

# Load trained weights
if os.path.exists(MODEL_SAVE_BEST):
    print(f"✅ Loading best model: {MODEL_SAVE_BEST}")
    checkpoint = torch.load(MODEL_SAVE_BEST, map_location=device, weights_only=False)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'best_acc' in checkpoint:
            print(f"📈 Model validation accuracy: {checkpoint['best_acc']:.4f}")
    else:
        model.load_state_dict(checkpoint)
else:
    raise FileNotFoundError("❌ No trained model found!")

model = model.to(device)
model.eval()

# Evaluation
print(f"\n🧪 Running evaluation on {len(test_data)} samples...")

correct = 0
total = 0
class_correct = [0] * NUM_CLASSES
class_total = [0] * NUM_CLASSES

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Per-class accuracy
        for i in range(labels.size(0)):
            label = labels[i].item()
            class_total[label] += 1
            if predicted[i] == labels[i]:
                class_correct[label] += 1

# Results
accuracy = 100 * correct / total
print(f"\n🎯 Overall Accuracy: {accuracy:.2f}%")

print(f"\n📋 Per-Class Accuracy:")
for i, class_name in enumerate(class_names):
    if class_total[i] > 0:
        class_acc = 100 * class_correct[i] / class_total[i]
        print(f"  {class_name}: {class_acc:.2f}% ({class_correct[i]}/{class_total[i]})")
    else:
        print(f"  {class_name}: 0.00% (0/0)")

# Check for overfitting
print(f"\n🔍 OVERFITTING ANALYSIS:")
print(f"  Training accuracy was ~99%")
print(f"  Test accuracy is {accuracy:.2f}%")
if accuracy < 95:
    print(f"  ⚠️  Significant overfitting detected!")
    print(f"  Consider:")
    print(f"    - More data augmentation")
    print(f"    - Stronger regularization")
    print(f"    - Early stopping")
    print(f"    - Reduce model complexity")
else:
    print(f"  ✅ Model generalization appears good")

print(f"\n✅ Test completed!")