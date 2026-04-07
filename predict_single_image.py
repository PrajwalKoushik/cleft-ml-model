import torch
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import sys
import os
import numpy as np

# Model paths
model_path_best = "cleft_lip_model_best.pth"
model_path_final = "cleft_lip_model_final.pth"

# Classes
class_names = ["cleft", "normal", "not_ultrasound"]

# Transform (MUST MATCH TRAINING - ImageNet normalization)
img_size = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

# Load model - MobileNetV2 (matches train.py)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.mobilenet_v2(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, len(class_names))
)

if os.path.exists(model_path_best):
    print(f"✅ Loading best model: {model_path_best}")
    checkpoint = torch.load(model_path_best, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
elif os.path.exists(model_path_final):
    print(f"✅ Loading final model: {model_path_final}")
    checkpoint = torch.load(model_path_final, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
else:
    raise FileNotFoundError("❌ No trained model found! Please run train.py first.")

model = model.to(device)
model.eval()

# -----------------------------
# Extra check: ultrasound filter
# -----------------------------
def looks_like_ultrasound(pil_img):
    gray = pil_img.convert("L")
    arr = np.array(gray)
    mean_intensity = np.mean(arr)
    std_intensity = np.std(arr)
    # heuristic ranges, you can tune these
    return 30 < mean_intensity < 200 and 10 < std_intensity < 80

# Get image path from command line
if len(sys.argv) < 2:
    print("Usage: python predict_single_image.py <image_path>")
    sys.exit(1)

image_path = sys.argv[1]
if not os.path.exists(image_path):
    print(f"❌ Image not found: {image_path}")
    sys.exit(1)

# Load and preprocess image
image = Image.open(image_path).convert("RGB")

# Check if it looks like an ultrasound
if not looks_like_ultrasound(image):
    print(f"⚠️  Warning: {image_path} may not be an ultrasound image.")
    print(f"   Proceeding with prediction anyway...\n")

input_tensor = transform(image).unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    outputs = model(input_tensor)
    probs = torch.softmax(outputs, dim=1)
    confidence, pred = torch.max(probs, 1)
    predicted_class = class_names[pred.item()]

# Display results
print(f"🖼 Image: {image_path}")
print(f"\n📊 Prediction Results:")
print(f"  Predicted Class: {predicted_class}")
print(f"  Confidence: {confidence.item():.4f} ({confidence.item()*100:.2f}%)")

print(f"\n📈 All Class Probabilities:")
for i, class_name in enumerate(class_names):
    prob = probs[0][i].item()
    print(f"  {class_name:15s}: {prob:.4f} ({prob*100:.2f}%)")

# Threshold check
if confidence.item() < 0.7:
    print(f"\n⚠️  WARNING: Low confidence ({confidence.item():.2f})")
    print(f"   Image might not be ultrasound or unclear.")
    print(f"   Consider manual review.")
else:
    print(f"\n✅ High confidence prediction!")