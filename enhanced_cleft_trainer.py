"""
Enhanced Cleft Detection Trainer
Specialized training script focused on improving cleft lip detection accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
import time
import os
import copy

# Configuration
data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_EPOCHS = 25
LEARNING_RATE = 0.0001
MODEL_SAVE_BEST = "cleft_lip_model_enhanced.pth"
MODEL_SAVE_FINAL = "cleft_lip_model_enhanced_final.pth"

# Enhanced Training Settings for Cleft Detection
USE_FOCAL_LOSS = True
USE_MIXUP = False
MIXUP_ALPHA = 0.2
FOCAL_GAMMA = 3.0  # Even higher focus on hard examples
LABEL_SMOOTHING = 0.15  # Increased label smoothing

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cpu")  # Force CPU
print(f"🖥️ Using device: {device}")

# Enhanced Data Augmentation for Cleft Class
# More aggressive augmentation for minority classes
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),  # Increased rotation
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.4),
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
    'valid': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
}

# Custom Focal Loss with higher gamma for cleft detection
class FocalLoss(nn.Module):
    def __init__(self, gamma=3.0, alpha=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss()(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Mixup augmentation
def mixup_data(x, y, alpha=0.2):
    """Compute the mixup data. Return mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index,:]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_model(model, dataloaders, dataset_sizes, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_epoch = 0
    
    # Track per-class accuracy
    class_names = dataloaders['train'].dataset.classes
    best_per_class_acc = {name: 0.0 for name in class_names}

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 20)

        # Each epoch has a training and validation phase
        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            
            # Per-class tracking
            class_correct = {name: 0 for name in class_names}
            class_total = {name: 0 for name in class_names}

            # Iterate over data
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # Zero the parameter gradients
                optimizer.zero_grad()

                # Forward pass with mixup
                with torch.set_grad_enabled(phase == 'train'):
                    if phase == 'train' and USE_MIXUP:
                        inputs, labels_a, labels_b, lam = mixup_data(inputs, labels, MIXUP_ALPHA)
                        inputs, labels_a, labels_b = map(torch.autograd.Variable, (inputs, labels_a, labels_b))
                        outputs = model(inputs)
                        loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)

                    _, preds = torch.max(outputs, 1)

                    # Backward pass + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # Statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Per-class statistics
                for i in range(len(labels)):
                    label = class_names[labels[i]]
                    class_correct[label] += (preds[i] == labels[i]).item()
                    class_total[label] += 1

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            
            # Calculate per-class accuracy
            per_class_acc = {}
            for class_name in class_names:
                if class_total[class_name] > 0:
                    per_class_acc[class_name] = class_correct[class_name] / class_total[class_name]
                else:
                    per_class_acc[class_name] = 0.0

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            for class_name in class_names:
                print(f'  {class_name}: {per_class_acc[class_name]:.4f}')

            # Deep copy the model if it's the best accuracy so far
            if phase == 'valid' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_epoch = epoch
                best_per_class_acc = per_class_acc.copy()
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_acc,
                    'classes': class_names
                }, MODEL_SAVE_BEST)
                print(f'  📦 Saved new best model with accuracy: {best_acc:.4f}')

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f} at epoch {best_epoch+1}')
    
    print('\n📊 BEST MODEL PER-CLASS ACCURACY:')
    for class_name, acc in best_per_class_acc.items():
        print(f'  {class_name}: {acc:.4f}')
        
    # Load best model weights
    model.load_state_dict(best_model_wts)
    return model

def main():
    print("="*60)
    print("🦷 ENHANCED CLEFT DETECTION TRAINER")
    print("="*60)
    
    # Data loading
    print("\n📂 Loading datasets...")
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                      for x in ['train', 'valid']}
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}
    class_names = image_datasets['train'].classes
    print(f"  Classes: {class_names}")
    print(f"  Train size: {dataset_sizes['train']}")
    print(f"  Valid size: {dataset_sizes['valid']}")

    # Create data loaders
    # Use weighted sampler to handle class imbalance
    train_targets = [sample[1] for sample in image_datasets['train'].samples]
    class_counts = np.bincount(train_targets)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[train_targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, sampler=sampler, num_workers=0),
        'valid': DataLoader(image_datasets['valid'], batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    }

    # Create model
    print("\n🧠 Creating MobileNetV2 model...")
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, len(class_names))
    )
    model = model.to(device)

    # Loss function
    if USE_FOCAL_LOSS:
        print(f"\n🔥 Using Focal Loss with gamma={FOCAL_GAMMA}")
        criterion = FocalLoss(gamma=FOCAL_GAMMA)
    else:
        print(f"\n⚖️ Using CrossEntropy Loss with label smoothing={LABEL_SMOOTHING}")
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    # Scheduler
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # Train the model
    print("\n🚀 Starting training...")
    model = train_model(model, dataloaders, dataset_sizes, criterion, optimizer, exp_lr_scheduler, NUM_EPOCHS)

    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': class_names
    }, MODEL_SAVE_FINAL)
    print(f"\n💾 Final model saved as {MODEL_SAVE_FINAL}")

if __name__ == '__main__':
    main()