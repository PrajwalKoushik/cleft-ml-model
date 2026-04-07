"""
Enhanced Prediction Script with Test-Time Augmentation (TTA)
Provides more accurate predictions through ensemble techniques
"""

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import sys
import os
import numpy as np

# Model configuration
MODEL_PATH_BEST = "cleft_lip_model_best.pth"
MODEL_PATH_FINAL = "cleft_lip_model_final.pth"
CLASS_NAMES = ["cleft", "normal", "not_ultrasound"]
IMG_SIZE = 224

# ImageNet normalization (MUST match training)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================================
# Test-Time Augmentation Transforms
# =========================================================================

def get_tta_transforms():
    """Returns list of different augmentations for TTA"""
    base_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    
    tta_transforms = [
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
        # Slight rotation left
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomRotation(degrees=(5, 5)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ]),
        # Slight rotation right
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomRotation(degrees=(-5, -5)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ]),
        # Brightness adjustment
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ColorJitter(brightness=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ]),
    ]
    
    return tta_transforms

# =========================================================================
# Load Model
# =========================================================================

def load_model(model_path):
    """Load the trained MobileNetV2 model"""
    print(f"📂 Loading model from: {model_path}")
    
    # Create MobileNetV2 architecture
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, len(CLASS_NAMES))
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'best_acc' in checkpoint:
            print(f"✅ Model accuracy: {checkpoint['best_acc']:.4f}")
        if 'best_f1' in checkpoint:
            print(f"✅ Model F1 score: {checkpoint['best_f1']:.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    print(f"✅ Model loaded successfully on {device}")
    
    return model

# =========================================================================
# Prediction Functions
# =========================================================================

def predict_with_tta(model, image_path, num_tta=5):
    """
    Predict with Test-Time Augmentation
    
    Args:
        model: Trained model
        image_path: Path to image
        num_tta: Number of TTA transforms to use
    
    Returns:
        Dictionary with prediction results
    """
    # Load image
    image = Image.open(image_path).convert("RGB")
    
    # Get TTA transforms
    tta_transforms = get_tta_transforms()[:num_tta]
    
    # Collect predictions from all augmentations
    all_probs = []
    
    with torch.no_grad():
        for i, transform in enumerate(tta_transforms):
            # Apply transform
            input_tensor = transform(image).unsqueeze(0).to(device)
            
            # Get prediction
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
    
    # Average probabilities across all augmentations
    avg_probs = np.mean(all_probs, axis=0)[0]
    
    # Get final prediction
    predicted_idx = np.argmax(avg_probs)
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = avg_probs[predicted_idx] * 100
    
    # Calculate variance (uncertainty)
    prob_variance = np.var([p[0][predicted_idx] for p in all_probs])
    
    # Create detailed results
    class_probabilities = {
        CLASS_NAMES[i]: float(avg_probs[i] * 100) for i in range(len(CLASS_NAMES))
    }
    
    return {
        'predicted_class': predicted_class,
        'confidence': confidence,
        'probabilities': class_probabilities,
        'uncertainty': prob_variance,
        'num_tta': num_tta
    }

def predict_simple(model, image_path):
    """Simple prediction without TTA"""
    image = Image.open(image_path).convert("RGB")
    
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    
    predicted_class = CLASS_NAMES[predicted.item()]
    confidence_percent = confidence.item() * 100
    
    class_probabilities = {
        CLASS_NAMES[i]: float(probs[0][i].item() * 100) for i in range(len(CLASS_NAMES))
    }
    
    return {
        'predicted_class': predicted_class,
        'confidence': confidence_percent,
        'probabilities': class_probabilities
    }

# =========================================================================
# Ultrasound Filter
# =========================================================================

def looks_like_ultrasound(pil_img):
    """Basic heuristic to check if image looks like ultrasound"""
    gray = pil_img.convert("L")
    arr = np.array(gray)
    mean_intensity = np.mean(arr)
    std_intensity = np.std(arr)
    return 30 < mean_intensity < 200 and 10 < std_intensity < 80

# =========================================================================
# Main Execution
# =========================================================================

if __name__ == "__main__":
    # Parse arguments
    if len(sys.argv) < 2:
        print("Usage: python enhanced_predict.py <image_path> [--simple] [--tta N]")
        print("\nOptions:")
        print("  --simple    Use simple prediction (faster)")
        print("  --tta N     Use N TTA transforms (default: 5)")
        sys.exit(1)
    
    image_path = sys.argv[1]
    use_tta = '--simple' not in sys.argv
    num_tta = 5
    
    # Parse TTA count
    if '--tta' in sys.argv:
        tta_idx = sys.argv.index('--tta')
        if tta_idx + 1 < len(sys.argv):
            num_tta = int(sys.argv[tta_idx + 1])
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)
    
    # Load model
    if os.path.exists(MODEL_PATH_BEST):
        model = load_model(MODEL_PATH_BEST)
    elif os.path.exists(MODEL_PATH_FINAL):
        model = load_model(MODEL_PATH_FINAL)
    else:
        print("❌ No trained model found! Please run train.py first.")
        sys.exit(1)
    
    # Check if looks like ultrasound
    image = Image.open(image_path).convert("RGB")
    if not looks_like_ultrasound(image):
        print(f"⚠️  Image may not be an ultrasound. Proceeding anyway...")
    
    # Make prediction
    print(f"\n{'='*60}")
    print(f"🔍 PREDICTION ANALYSIS")
    print(f"{'='*60}")
    print(f"📷 Image: {image_path}")
    print(f"🎯 Method: {'TTA (' + str(num_tta) + ' augmentations)' if use_tta else 'Simple'}")
    print(f"{'='*60}\n")
    
    if use_tta:
        result = predict_with_tta(model, image_path, num_tta)
        print(f"✅ Predicted Class: {result['predicted_class']}")
        print(f"📊 Confidence: {result['confidence']:.2f}%")
        print(f"🎲 Uncertainty: {result['uncertainty']:.6f} (lower is better)")
    else:
        result = predict_simple(model, image_path)
        print(f"✅ Predicted Class: {result['predicted_class']}")
        print(f"📊 Confidence: {result['confidence']:.2f}%")
    
    print(f"\n📈 All Class Probabilities:")
    for class_name, prob in result['probabilities'].items():
        bar_length = int(prob / 2)
        bar = '█' * bar_length
        print(f"  {class_name:15s}: {prob:6.2f}% {bar}")
    
    # Interpretation
    print(f"\n{'='*60}")
    print(f"💡 INTERPRETATION")
    print(f"{'='*60}")
    
    confidence = result['confidence']
    pred_class = result['predicted_class']
    
    if confidence > 90:
        print(f"✅ HIGH confidence - Very likely {pred_class}")
    elif confidence > 75:
        print(f"✅ GOOD confidence - Likely {pred_class}")
    elif confidence > 60:
        print(f"⚠️  MODERATE confidence - Possibly {pred_class}")
    else:
        print(f"⚠️  LOW confidence - Uncertain prediction")
    
    if use_tta and result['uncertainty'] > 0.01:
        print(f"⚠️  High prediction uncertainty detected")
        print(f"   Consider manual review by medical professional")
    
    print(f"{'='*60}\n")
