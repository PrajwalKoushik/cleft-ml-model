"""
Advanced Training Script for Cleft Lip Detection
Optimized for Maximum Accuracy with Focal Loss, Mixup, and Advanced Techniques
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
import os
import time
import copy
import numpy as np
from collections import Counter
import random

# =========================================================================
# Configuration
# =========================================================================

data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"

# Enhanced Hyperparameters for Cleft Detection
BATCH_SIZE = 16  # Smaller batches for better gradient updates
NUM_EPOCHS = 30  # More epochs for better learning
IMG_SIZE = 224
LEARNING_RATE = 0.00005  # Even lower learning rate for stability
MODEL_SAVE_BEST = "cleft_lip_model_best.pth"
MODEL_SAVE_FINAL = "cleft_lip_model_final.pth"

# Enhanced Training Settings for Cleft Detection
USE_FOCAL_LOSS = True
USE_MIXUP = False
MIXUP_ALPHA = 0.2
FOCAL_GAMMA = 3.0  # Even higher gamma to focus more on hard examples like cleft cases
LABEL_SMOOTHING = 0.15  # Increased label smoothing

device = torch.device("cpu")  # Force CPU
print(f"🖥️ Using device: {device}")

# Check data structure
if not os.path.exists(os.path.join(data_dir, 'train')) or not os.path.exists(os.path.join(data_dir, 'valid')):
    print("❌ Data structure not found.")
    print(f"Please ensure '{data_dir}' contains 'train' and 'valid' subfolders")
    exit()

# =========================================================================
# Data Augmentation (IMPROVED - More conservative)
# =========================================================================

# Use ImageNet normalization for better transfer learning
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Enhanced Data Augmentation for Cleft Class
# More aggressive augmentation for minority classes
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),  # Increased rotation
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 1)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
    'valid': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
}

# =========================================================================
# Load Data with Class Balancing
# =========================================================================

image_datasets = {
    x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
    for x in ['train', 'valid']
}

# Calculate class weights for balanced training
train_targets = [s[1] for s in image_datasets['train'].samples]
class_counts = Counter(train_targets)
num_samples = len(train_targets)
class_names = image_datasets['train'].classes
NUM_CLASSES = len(class_names)

print(f"\n📊 Dataset Statistics:")
print(f"Classes: {class_names}")
print(f"Total training samples: {num_samples}")
for idx, class_name in enumerate(class_names):
    count = class_counts[idx]
    percentage = (count / num_samples) * 100
    print(f"  - {class_name}: {count} samples ({percentage:.1f}%)")

# Create weighted sampler for balanced training
class_weights = [num_samples / class_counts[i] for i in range(NUM_CLASSES)]
sample_weights = [class_weights[t] for t in train_targets]
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# DataLoaders (with balanced sampler for training)
dataloaders = {
    'train': DataLoader(
        image_datasets['train'],
        batch_size=BATCH_SIZE,
        sampler=sampler,  # Use weighted sampler
        num_workers=0
    ),
    'valid': DataLoader(
        image_datasets['valid'],
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
}

dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}

# =========================================================================
# Lightweight Model (MobileNetV2 - Better for CPU)
# =========================================================================

print(f"\n🤖 Loading MobileNetV2 (CPU-optimized)...")
model = models.mobilenet_v2(weights='IMAGENET1K_V1')

# Freeze early layers (transfer learning)
for param in model.features[:-3].parameters():  # Freeze all except last 3 layers
    param.requires_grad = False

# Replace classifier
model.classifier = nn.Sequential(
    nn.Dropout(0.3),  # Add dropout to prevent overfitting
    nn.Linear(model.last_channel, NUM_CLASSES)
)

model = model.to(device)

# Print trainable parameters
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"✅ Model loaded")
print(f"   Trainable parameters: {trainable_params:,}")
print(f"   Total parameters: {total_params:,}")
print(f"   Frozen: {total_params - trainable_params:,}")

# =========================================================================
# Advanced Loss Functions
# =========================================================================

# Focal Loss for handling hard examples
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # class weights
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

# Choose loss function
class_weights_tensor = torch.FloatTensor(class_weights).to(device)

if USE_FOCAL_LOSS:
    criterion = FocalLoss(alpha=class_weights_tensor, gamma=FOCAL_GAMMA)
    print(f"📊 Using Focal Loss (gamma={FOCAL_GAMMA}) with class weights")
else:
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=LABEL_SMOOTHING)
    print(f"📊 Using CrossEntropy Loss with label smoothing={LABEL_SMOOTHING}")

# Optimizer - only train unfrozen layers
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE,
    weight_decay=0.0001  # L2 regularization
)

# Learning rate scheduler
scheduler = lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    factor=0.5,
    patience=3,
    verbose=True
)

# =========================================================================
# Mixup Data Augmentation
# =========================================================================

def mixup_data(x, y, alpha=0.2):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# =========================================================================
# Advanced Training Function
# =========================================================================

def train_model(model, criterion, optimizer, scheduler, num_epochs=NUM_EPOCHS):
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_f1 = 0.0
    patience_counter = 0
    patience_limit = 4  # Early stopping (faster)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

    for epoch in range(num_epochs):
        print(f'\n{"="*60}')
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print(f'{"="*60}')

        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            
            # Per-class accuracy tracking
            class_correct = [0] * NUM_CLASSES
            class_total = [0] * NUM_CLASSES

            batch_count = 0
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    # Apply Mixup only during training
                    if phase == 'train' and USE_MIXUP and random.random() > 0.5:
                        inputs, labels_a, labels_b, lam = mixup_data(inputs, labels, MIXUP_ALPHA)
                        outputs = model(inputs)
                        loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                        _, preds = torch.max(outputs, 1)
                    else:
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        # Gradient clipping for stability
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Track per-class accuracy
                for i in range(len(labels)):
                    label = labels[i].item()
                    class_total[label] += 1
                    if preds[i] == labels[i]:
                        class_correct[label] += 1
                
                batch_count += 1
                if batch_count % 50 == 0:
                    print(f'  Batch {batch_count}/{len(dataloaders[phase])} - Loss: {loss.item():.4f}')

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            
            # Calculate simple F1 Score (without sklearn)
            precision_sum = 0.0
            recall_sum = 0.0
            f1_sum = 0.0
            valid_classes = 0
            
            for i in range(NUM_CLASSES):
                if class_total[i] > 0:
                    tp = class_correct[i]
                    fp = sum(class_correct) - tp
                    fn = class_total[i] - tp
                    
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    f1_class = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                    
                    f1_sum += f1_class
                    valid_classes += 1
            
            f1 = f1_sum / valid_classes if valid_classes > 0 else 0.0
            
            # Per-class accuracy
            print(f'\n{phase.upper()} Results:')
            print(f'  Overall - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, F1: {f1:.4f}')
            print(f'  Per-class accuracy:')
            for i, class_name in enumerate(class_names):
                if class_total[i] > 0:
                    class_acc = class_correct[i] / class_total[i]
                    print(f'    {class_name}: {class_acc:.4f} ({class_correct[i]}/{class_total[i]})')

            # Save history
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())
                history['val_f1'].append(f1)
                scheduler.step(epoch_acc)  # Adjust learning rate

            # Save best model based on F1 score (better metric for imbalanced data)
            if phase == 'valid':
                current_metric = f1  # Use F1 instead of accuracy
                if current_metric > best_f1:
                    best_f1 = current_metric
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_acc': best_acc,
                        'best_f1': best_f1,
                        'class_names': class_names
                    }, MODEL_SAVE_BEST)
                    print(f'\n⭐ New best model saved! Acc: {best_acc:.4f}, F1: {best_f1:.4f}')
                    patience_counter = 0
                else:
                    patience_counter += 1
                    print(f'\n⚠️ No improvement for {patience_counter} epoch(s)')
                
                # Early stopping
                if patience_counter >= patience_limit:
                    print(f'\n🛑 Early stopping triggered after {epoch + 1} epochs')
                    break
        
        # Early stopping check
        if patience_counter >= patience_limit:
            break

    time_elapsed = time.time() - since
    print(f'\n{"="*60}')
    print(f'✅ Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'⭐ Best validation accuracy: {best_acc:.4f}')
    print(f'⭐ Best validation F1 score: {best_f1:.4f}')
    print(f'{"="*60}')

    # Load best model weights
    model.load_state_dict(best_model_wts)
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'best_acc': best_acc,
        'best_f1': best_f1
    }, MODEL_SAVE_FINAL)
    print(f'💾 Final model saved as: {MODEL_SAVE_FINAL}')
    
    return model, history

# =========================================================================
# Main Training
# =========================================================================

if __name__ == '__main__':
    print("\n🚀 Starting OPTIMIZED training...")
    print(f"⏱️ Estimated time: {NUM_EPOCHS * 5}-{NUM_EPOCHS * 10} minutes")
    print(f"💡 Optimizations enabled:")
    print(f"   - Focal Loss: {USE_FOCAL_LOSS}")
    print(f"   - Mixup Augmentation: {USE_MIXUP}")
    print(f"   - Label Smoothing: {LABEL_SMOOTHING}")
    print(f"   - Balanced Dataset: ✓")
    print(f"   - Gradient Clipping: ✓")
    print(f"   - F1-based model selection: ✓\n")
    
    trained_model, history = train_model(
        model, criterion, optimizer, scheduler, num_epochs=NUM_EPOCHS
    )
    
    print("\n✅ Training completed!")
    print(f"📁 Model saved to: {MODEL_SAVE_BEST}")
    print(f"\nNext steps:")
    print(f"  1. Run test.py to evaluate the model")
    print(f"  2. Run enhanced_predict.py for predictions with TTA")
    print(f"  3. Check accuracy improvements")