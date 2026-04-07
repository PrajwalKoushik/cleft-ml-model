"""
Compare prediction methods to help make decisions
Compares simple vs TTA predictions side-by-side
"""

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import sys
import os
import time
import numpy as np

# Model configuration
MODEL_PATH = "cleft_lip_model_best.pth"
CLASS_NAMES = ["cleft", "normal", "not_ultrasound"]
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================================
# Load Model
# =========================================================================

def load_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, len(CLASS_NAMES))
    )
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        sys.exit(1)
    
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    return model

# =========================================================================
# Prediction Methods
# =========================================================================

def predict_simple(model, image):
    """Simple single prediction"""
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
    
    return probs.cpu().numpy()[0]

def predict_with_tta(model, image, num_tta=5):
    """Prediction with Test-Time Augmentation"""
    transforms_list = [
        # Original
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ]),
        # Horizontal flip
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ]),
        # Rotation left
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomRotation(degrees=(5, 5)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ]),
        # Rotation right
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomRotation(degrees=(-5, -5)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ]),
        # Brightness
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ColorJitter(brightness=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ]),
    ]
    
    all_probs = []
    with torch.no_grad():
        for transform in transforms_list[:num_tta]:
            input_tensor = transform(image).unsqueeze(0).to(device)
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
    
    return np.mean(all_probs, axis=0)[0]

# =========================================================================
# Main Comparison
# =========================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python compare_predictions.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)
    
    # Load model and image
    print(f"📂 Loading model...")
    model = load_model()
    image = Image.open(image_path).convert("RGB")
    
    print(f"\n{'='*70}")
    print(f"PREDICTION COMPARISON")
    print(f"{'='*70}")
    print(f"Image: {image_path}\n")
    
    # Method 1: Simple Prediction
    print("Method 1: SIMPLE PREDICTION")
    print("-" * 70)
    start_time = time.time()
    probs_simple = predict_simple(model, image)
    time_simple = time.time() - start_time
    
    pred_simple = CLASS_NAMES[np.argmax(probs_simple)]
    conf_simple = np.max(probs_simple) * 100
    
    print(f"⏱️  Time: {time_simple:.3f} seconds")
    print(f"✅ Prediction: {pred_simple}")
    print(f"📊 Confidence: {conf_simple:.2f}%")
    print("\nProbabilities:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:15s}: {probs_simple[i]*100:6.2f}%")
    
    # Method 2: TTA with 5 augmentations
    print(f"\n{'='*70}")
    print("Method 2: TTA (5 AUGMENTATIONS)")
    print("-" * 70)
    start_time = time.time()
    probs_tta5 = predict_with_tta(model, image, num_tta=5)
    time_tta5 = time.time() - start_time
    
    pred_tta5 = CLASS_NAMES[np.argmax(probs_tta5)]
    conf_tta5 = np.max(probs_tta5) * 100
    
    print(f"⏱️  Time: {time_tta5:.3f} seconds")
    print(f"✅ Prediction: {pred_tta5}")
    print(f"📊 Confidence: {conf_tta5:.2f}%")
    print("\nProbabilities:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:15s}: {probs_tta5[i]*100:6.2f}%")
    
    # Comparison
    print(f"\n{'='*70}")
    print("COMPARISON & ANALYSIS")
    print("=" * 70)
    
    print(f"\nSpeed Comparison:")
    print(f"  Simple:    {time_simple:.3f}s (1.0x)")
    print(f"  TTA (5):   {time_tta5:.3f}s ({time_tta5/time_simple:.1f}x slower)")
    
    print(f"\nPrediction Agreement:")
    if pred_simple == pred_tta5:
        print(f"  ✅ Both methods agree: {pred_simple}")
        print(f"  High reliability!")
    else:
        print(f"  ⚠️  Methods DISAGREE!")
        print(f"     Simple: {pred_simple} ({conf_simple:.1f}%)")
        print(f"     TTA:    {pred_tta5} ({conf_tta5:.1f}%)")
        print(f"  → Trust TTA prediction (more robust)")
    
    print(f"\nConfidence Comparison:")
    conf_diff = abs(conf_tta5 - conf_simple)
    print(f"  Simple: {conf_simple:.2f}%")
    print(f"  TTA:    {conf_tta5:.2f}%")
    print(f"  Difference: {conf_diff:.2f}%")
    
    if conf_diff > 10:
        print(f"  ⚠️  Large confidence difference!")
        print(f"     Image may be ambiguous")
    
    # Calculate stability (variance across classes)
    prob_diff = np.abs(probs_tta5 - probs_simple)
    stability = 1.0 - np.mean(prob_diff)
    
    print(f"\nPrediction Stability: {stability*100:.1f}%")
    if stability > 0.95:
        print(f"  ✅ Very stable - simple prediction sufficient")
    elif stability > 0.85:
        print(f"  ⚠️  Moderate stability - TTA recommended")
    else:
        print(f"  ❌ Low stability - TTA strongly recommended")
    
    # Recommendation
    print(f"\n{'='*70}")
    print("RECOMMENDATION")
    print("=" * 70)
    
    if pred_simple == pred_tta5 and conf_simple > 85 and stability > 0.95:
        print("✅ USE SIMPLE PREDICTION")
        print("   - Predictions agree")
        print("   - High confidence")
        print("   - Stable results")
        print("   - 5x faster")
    elif conf_tta5 > 90:
        print("✅ USE TTA PREDICTION")
        print("   - Higher accuracy")
        print("   - More robust")
        print(f"   - Worth the extra {time_tta5:.1f}s")
    else:
        print("⚠️  MANUAL REVIEW RECOMMENDED")
        print("   - Low confidence from both methods")
        print("   - Image may be unclear or atypical")
        print("   - Consider expert review")
    
    print(f"{'='*70}\n")
