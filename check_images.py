import os
from PIL import Image
import sys

# IMPORTANT: Set to the exact name of your main data folder
data_dir =r"C:\Users\prajw\OneDrive\Desktop\CLEFT LIP\cleft_data\cleft_data"

# List of folders to check
folders_to_check = [
    os.path.join(data_dir, 'train', 'cleft'),
    os.path.join(data_dir, 'train', 'normal'),
    os.path.join(data_dir, 'train', 'not_ultrasound'),
    os.path.join(data_dir, 'valid', 'cleft'),
    os.path.join(data_dir, 'valid', 'normal'),
    os.path.join(data_dir, 'valid', 'not_ultrasound')
]

corrupt_files = []
total_checked = 0

print("--- Starting integrity check. This may take a minute... ---")

for class_path in folders_to_check:
    if not os.path.exists(class_path):
        print(f"Skipping: {class_path} not found.")
        continue

    print(f"\nScanning folder: {class_path}")
    
    # Iterate through all files in the current folder
    for filename in os.listdir(class_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            file_path = os.path.join(class_path, filename)
            total_checked += 1
            
            try:
                # Attempt to open the image file
                img = Image.open(file_path)
                # Force PIL to load the data (this often triggers the corruption error)
                img.verify() 
                # Re-open and load fully (for deeper checks)
                img = Image.open(file_path)
                img.load() 

                # Optional: Check for zero-byte files
                if os.path.getsize(file_path) == 0:
                    corrupt_files.append(f"ZERO-BYTE: {file_path}")
                
            except Exception as e:
                # If any error occurs during loading, the file is corrupt
                corrupt_files.append(f"CORRUPTED ({type(e).__name__}): {file_path}")

print("\n--- Integrity Check Complete ---")
print(f"Total files checked: {total_checked}")

if corrupt_files:
    print("\n🚨 **CRITICAL: The following files are corrupted and must be removed:**")
    for bad_file in corrupt_files:
        print(f"❌ {bad_file}")
    print("\n**Action:** Delete these files from your dataset and run train.py again.")
    sys.exit(1)
else:
    print("\n✅ **Success!** No corrupt or zero-byte files found. Your dataset is clean.")