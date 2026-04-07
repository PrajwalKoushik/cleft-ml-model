import os
from pathlib import Path
from collections import defaultdict

# Configuration
DATA_DIRS = [
    r"C:\left lipp\ML\cleft_data\cleft_data\train",           # Your main training data
    r"C:\left lipp\ML\cleft_data\cleft_data\valid",             # Validation data (if you have it)
    r"C:\left lipp\ML\cleft_data\cleft_data\test",  # After balancing
]

def count_images_in_directory(directory):
    """Count images in each class folder"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    if not Path(directory).exists():
        return None
    
    class_counts = {}
    total = 0
    
    for class_dir in sorted(Path(directory).iterdir()):
        if not class_dir.is_dir():
            continue
        
        count = sum(1 for f in class_dir.iterdir() 
                   if f.is_file() and f.suffix.lower() in image_extensions)
        
        class_counts[class_dir.name] = count
        total += count
    
    return class_counts, total

def print_dataset_summary(directory, class_counts, total):
    """Pretty print the dataset summary"""
    print(f"\n📁 {directory}")
    print("=" * 70)
    
    if class_counts is None:
        print("   ⚠️  Directory not found!")
        return
    
    if not class_counts:
        print("   ⚠️  No class folders found!")
        return
    
    # Print each class
    for class_name, count in sorted(class_counts.items()):
        percentage = (count / total * 100) if total > 0 else 0
        bar_length = int(percentage / 2)  # Scale to 50 chars max
        bar = "█" * bar_length + "░" * (50 - bar_length)
        
        print(f"   {class_name:20s}: {count:6d} images ({percentage:5.1f}%) {bar}")
    
    print("-" * 70)
    print(f"   {'TOTAL':20s}: {total:6d} images")
    print("=" * 70)

def calculate_balance_ratio(class_counts):
    """Calculate the balance ratio"""
    if not class_counts or len(class_counts) < 2:
        return None
    
    counts = sorted(class_counts.values())
    if counts[0] == 0:
        return float('inf')
    
    # Ratio of majority to minority class
    return counts[-1] / counts[0]

def main():
    print("\n" + "=" * 70)
    print("📊 IMAGE DATASET COUNTER")
    print("=" * 70)
    
    all_results = {}
    
    # Count images in all directories
    for data_dir in DATA_DIRS:
        result = count_images_in_directory(data_dir)
        if result:
            class_counts, total = result
            all_results[data_dir] = (class_counts, total)
            print_dataset_summary(data_dir, class_counts, total)
        else:
            print(f"\n📁 {data_dir}")
            print("=" * 70)
            print("   ⚠️  Directory not found!")
            print("=" * 70)
    
    # Print balance analysis
    if all_results:
        print("\n" + "=" * 70)
        print("⚖️  BALANCE ANALYSIS")
        print("=" * 70)
        
        for data_dir, (class_counts, total) in all_results.items():
            ratio = calculate_balance_ratio(class_counts)
            if ratio:
                print(f"\n   {data_dir}:")
                if ratio < 3:
                    status = "✅ Well balanced"
                elif ratio < 10:
                    status = "⚠️  Moderately imbalanced"
                else:
                    status = "❌ Severely imbalanced"
                print(f"      Majority/Minority ratio: {ratio:.1f}x {status}")
    
    # Print recommendations
    print("\n" + "=" * 70)
    print("💡 RECOMMENDATIONS")
    print("=" * 70)
    
    # Check if we have the main training data
    if "data/train" in all_results:
        class_counts, total = all_results["data/train"]
        
        if "not_ultrasound" in class_counts:
            not_us_count = class_counts["not_ultrasound"]
            other_counts = [c for name, c in class_counts.items() if name != "not_ultrasound"]
            
            if other_counts:
                medical_total = sum(other_counts)
                
                print(f"\n   Current 'not_ultrasound': {not_us_count:,} images")
                print(f"   Medical classes total: {medical_total:,} images")
                print(f"\n   Suggested target counts for 'not_ultrasound':")
                print(f"      • Ratio 2.0: {medical_total * 2:,} images (conservative)")
                print(f"      • Ratio 3.0: {medical_total * 3:,} images (recommended)")
                print(f"      • Ratio 5.0: {medical_total * 5:,} images (larger dataset)")
                
                if not_us_count > medical_total * 10:
                    print(f"\n   ⚠️  Your dataset is severely imbalanced!")
                    print(f"   Consider using remove_excess_images.py to balance it.")
    
    print("\n" + "=" * 70)
    print("✨ Done!")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()