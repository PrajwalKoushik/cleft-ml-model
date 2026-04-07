"""
Specialized Cleft Detection Trainer
This script focuses specifically on improving cleft detection accuracy
by using techniques designed for the minority class.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
import time
import os

# Configuration
data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 0.00005
MODEL_SAVE_BEST = "cleft_lip_model_cleft_improved.pth"

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cpu")
print(f"🖥️ Using device: {device}")

# Specialized transforms for cleft detection
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(30),  # High rotation for cleft variations
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.25),
        transforms.RandomAffine(degrees=0, translate=(0.25, 0.25), scale=(0.75, 1.25)),
        transforms.RandomPerspective(distortion_scale=0.5, p=0.6),
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.5)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
    'valid': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ]),
}

class FocalLoss(nn.Module):
    def __init__(self, gamma=3.5, alpha=None, reduction='mean'):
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

def get_cleft_weighted_sampler(dataset):
    """Create a sampler that gives higher weight to cleft samples"""
    targets = [sample[1] for sample in dataset.samples]
    class_counts = np.bincount(targets)
    class_weights = 1.0 / class_counts
    
    # Give extra weight to cleft class (index 0)
    class_weights[0] = class_weights[0] * 2.0  # Double weight for cleft class
    
    sample_weights = class_weights[targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    return sampler

def train_cleft_specialized():
    print("="*60)
    print("🦷 SPECIALIZED CLEFT DETECTION TRAINER")
    print("="*60)
    
    # Load datasets
    print("\n📂 Loading datasets...")
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), data_transforms['train'])
    valid_dataset = datasets.ImageFolder(os.path.join(data_dir, 'valid'), data_transforms['valid'])
    
    print(f"  Classes: {train_dataset.classes}")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Valid samples: {len(valid_dataset)}")
    
    # Create weighted samplers
    train_sampler = get_cleft_weighted_sampler(train_dataset)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Create model
    print("\n🧠 Creating MobileNetV2 model...")
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, len(train_dataset.classes))
    )
    model = model.to(device)
    
    # Load existing model if available
    if os.path.exists("cleft_lip_model_best.pth"):
        print("  🔁 Loading existing model weights...")
        checkpoint = torch.load("cleft_lip_model_best.pth", map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Loss function - specialized for cleft detection
    criterion = FocalLoss(gamma=3.5)  # Higher gamma for hard examples
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    
    # Training loop
    best_acc = 0.0
    best_cleft_acc = 0.0
    
    print(f"\n🚀 Starting specialized training for {NUM_EPOCHS} epochs...")
    print("  Focal Loss gamma: 3.5")
    print("  Cleft class sampling weight: 2.0x")
    print("  Enhanced data augmentation")
    
    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 30)
        
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        cleft_corrects = 0
        cleft_total = 0
        
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
            # Track cleft class accuracy
            for i in range(len(labels)):
                if labels[i] == 0:  # cleft class
                    cleft_total += 1
                    if preds[i] == labels[i]:
                        cleft_corrects += 1
        
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)
        cleft_acc = cleft_corrects / cleft_total if cleft_total > 0 else 0
        
        print(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        print(f'  Cleft Accuracy: {cleft_acc:.4f}')
        
        # Validation phase
        model.eval()
        val_running_corrects = 0
        val_cleft_corrects = 0
        val_cleft_total = 0
        
        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                
                val_running_corrects += torch.sum(preds == labels.data)
                
                # Track cleft class accuracy
                for i in range(len(labels)):
                    if labels[i] == 0:  # cleft class
                        val_cleft_total += 1
                        if preds[i] == labels[i]:
                            val_cleft_corrects += 1
        
        val_epoch_acc = val_running_corrects.double() / len(valid_dataset)
        val_cleft_acc = val_cleft_corrects / val_cleft_total if val_cleft_total > 0 else 0
        
        print(f'Valid Acc: {val_epoch_acc:.4f}')
        print(f'  Cleft Accuracy: {val_cleft_acc:.4f}')
        
        # Save best model based on cleft accuracy
        if val_cleft_acc > best_cleft_acc:
            best_cleft_acc = val_cleft_acc
            best_acc = val_epoch_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'best_acc': best_acc,
                'cleft_acc': best_cleft_acc,
                'epoch': epoch,
                'classes': train_dataset.classes
            }, MODEL_SAVE_BEST)
            print(f'  📦 Saved new best model with cleft accuracy: {best_cleft_acc:.4f}')
    
    print(f"\n🎯 TRAINING COMPLETE")
    print(f"  Best Overall Accuracy: {best_acc:.4f}")
    print(f"  Best Cleft Accuracy: {best_cleft_acc:.4f}")
    print(f"  Model saved as: {MODEL_SAVE_BEST}")

if __name__ == '__main__':
    train_cleft_specialized()