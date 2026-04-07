"""
Cleft Image Augmentation Script
Generates augmented versions of cleft images to increase dataset size
"""

import os
import shutil
from PIL import Image
import torchvision.transforms as transforms
import random

# Configuration
data_dir = r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"
cleft_train_dir = os.path.join(data_dir, "train", "cleft")
augmented_dir = os.path.join(data_dir, "train", "cleft_augmented")

# Create augmented directory if it doesn't exist
os.makedirs(augmented_dir, exist_ok=True)

# Aggressive augmentation transforms for cleft images
augmentation_transforms = [
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
]

print("="*60)
print("🪄 CLEFT IMAGE AUGMENTATION")
print("="*60)

# Get all cleft images
cleft_images = [f for f in os.listdir(cleft_train_dir) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

print(f"Found {len(cleft_images)} cleft images")
print(f"Generating augmented versions...")

# Generate augmented images
generated_count = 0
for img_name in cleft_images:
    try:
        # Load image
        img_path = os.path.join(cleft_train_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # Apply each augmentation 2-3 times per image
        for i in range(random.randint(2, 3)):
            # Apply random augmentations
            augmented_image = image
            for transform in random.sample(augmentation_transforms, k=random.randint(2, 4)):
                augmented_image = transform(augmented_image)
            
            # Save augmented image
            base_name, ext = os.path.splitext(img_name)
            new_name = f"{base_name}_aug_{generated_count}{ext}"
            new_path = os.path.join(augmented_dir, new_name)
            
            augmented_image.save(new_path)
            generated_count += 1
            
            if generated_count % 50 == 0:
                print(f"  Generated {generated_count} augmented images...")
                
    except Exception as e:
        print(f"  Error processing {img_name}: {e}")

print(f"\n✅ Generated {generated_count} augmented cleft images")
print(f"   Saved to: {augmented_dir}")

# Update dataset structure to include augmented images
print(f"\n📋 To use augmented images:")
print(f"   1. Move images from {augmented_dir} to {cleft_train_dir}")
print(f"   2. Or create a symlink/shortcut")
print(f"   3. Retrain the model")

print(f"\n📊 New dataset size estimate:")
print(f"   Original cleft images: {len(cleft_images)}")
print(f"   Augmented cleft images: {generated_count}")
print(f"   Total cleft images: {len(cleft_images) + generated_count}")

print("\n" + "="*60)
print("💡 TIP: More diverse training data = better model performance!")
print("="*60)