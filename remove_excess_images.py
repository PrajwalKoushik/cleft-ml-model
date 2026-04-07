import os
import random
import shutil
from pathlib import Path

# Configuration
DATA_DIR = r"C:\left lipp\ML\cleft_data\cleft_data\train"  # Change this to your actual data directory
NOT_ULTRASOUND_CLASS = "not_ultrasound"
TARGET_COUNT = 1850  # How many not_ultrasound images you want to KEEP

# Set to True to actually delete, False for dry run (preview only)
DRY_RUN = False  # Change to False when ready to delete

def get_image_files(directory):
    """Get all image files from a directory"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = []
    
    for file in Path(directory).iterdir():
        if file.is_file() and file.suffix.lower() in image_extensions:
            image_files.append(file)
    
    return image_files

def remove_excess_images(data_dir, class_name, target_count, dry_run=True):
    """
    Remove excess images from a class directory
    
    Args:
        data_dir: Base data directory
        class_name: Class folder name (e.g., 'not_ultrasound')
        target_count: How many images to KEEP
        dry_run: If True, only preview changes without deleting
    """
    class_dir = Path(data_dir) / class_name
    
    if not class_dir.exists():
        print(f"❌ Error: Directory not found: {class_dir}")
        return
    
    # Get all image files
    image_files = get_image_files(class_dir)
    current_count = len(image_files)
    
    print(f"\n📊 Current Status:")
    print(f"   Class: {class_name}")
    print(f"   Current images: {current_count}")
    print(f"   Target images: {target_count}")
    
    if current_count <= target_count:
        print(f"✅ No need to remove images! Current count ({current_count}) is already at or below target ({target_count})")
        return
    
    to_remove_count = current_count - target_count
    print(f"   Images to remove: {to_remove_count}")
    
    # Randomly select files to remove
    random.seed(42)  # For reproducibility
    files_to_remove = random.sample(image_files, to_remove_count)
    
    if dry_run:
        print(f"\n🔍 DRY RUN MODE - No files will be deleted")
        print(f"\nPreview of files that WOULD be removed:")
        for i, file in enumerate(files_to_remove[:10], 1):
            print(f"   {i}. {file.name}")
        if to_remove_count > 10:
            print(f"   ... and {to_remove_count - 10} more files")
        
        print(f"\n⚠️  To actually delete these files, set DRY_RUN = False in the script")
        return
    
    # Actually remove files
    print(f"\n🗑️  Removing {to_remove_count} images...")
    
    # Optional: Create backup directory
    backup_dir = Path(data_dir) / f"{class_name}_backup"
    create_backup = input(f"\n💾 Create backup before deleting? (yes/no): ").strip().lower()
    
    if create_backup == 'yes':
        backup_dir.mkdir(exist_ok=True)
        print(f"   Creating backup in: {backup_dir}")
        for file in files_to_remove:
            shutil.copy2(file, backup_dir / file.name)
        print(f"   ✅ Backup created!")
    
    # Delete files
    removed_count = 0
    for file in files_to_remove:
        try:
            file.unlink()
            removed_count += 1
        except Exception as e:
            print(f"   ⚠️  Error removing {file.name}: {e}")
    
    print(f"\n✅ Successfully removed {removed_count} images!")
    print(f"   Remaining images: {current_count - removed_count}")

def main():
    print("=" * 60)
    print("🗑️  IMAGE REMOVAL TOOL")
    print("=" * 60)
    
    # Check if data directory exists
    if not Path(DATA_DIR).exists():
        print(f"\n❌ Error: Data directory not found: {DATA_DIR}")
        print(f"   Please update DATA_DIR in the script to point to your data folder")
        return
    
    # Show current dataset statistics
    print(f"\n📁 Analyzing directory: {DATA_DIR}")
    print("-" * 60)
    
    total_images = 0
    for class_dir in Path(DATA_DIR).iterdir():
        if class_dir.is_dir():
            image_files = get_image_files(class_dir)
            count = len(image_files)
            total_images += count
            percentage = (count / 25262 * 100) if count > 0 else 0
            print(f"   {class_dir.name}: {count} images ({percentage:.1f}%)")
    
    print(f"\n   TOTAL: {total_images} images")
    print("-" * 60)
    
    # Run the removal
    remove_excess_images(
        data_dir=DATA_DIR,
        class_name=NOT_ULTRASOUND_CLASS,
        target_count=TARGET_COUNT,
        dry_run=DRY_RUN
    )
    
    print("\n" + "=" * 60)
    print("✨ Done!")
    print("=" * 60)

if __name__ == "__main__":
    main()