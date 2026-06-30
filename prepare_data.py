import os
import shutil
from pathlib import Path
import csv

def prepare_data(source_dir, dest_dir):
    source_path = Path(source_dir)
    dest_path = Path(dest_dir)
    
    # Create target directories for PyTorch ImageFolder structure
    pavement_dir = dest_path / "pavement"
    normal_dir = dest_path / "normal"
    
    pavement_dir.mkdir(parents=True, exist_ok=True)
    normal_dir.mkdir(parents=True, exist_ok=True)
    
    csv_data = []
    
    # Supported image extensions
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    
    print(f"Scanning {source_dir} for images...")
    
    found_files = []
    for ext in extensions:
        found_files.extend(source_path.rglob(ext))
        
    copied_count = 0
    for img_path in found_files:
        filename = img_path.name.lower()
        
        label = None
        target_dir = None
        
        # Check if the filename matches our target classes
        if '_pavement' in filename:
            label = 'pavement'
            target_dir = pavement_dir
        elif 'normal' in filename:
            label = 'normal'
            target_dir = normal_dir
            
        if label:
            # Create a unique filename by appending the parent folder name
            # This avoids overwriting if files have same names in different subfolders
            new_filename = f"{img_path.parent.name}_{img_path.name}"
            target_path = target_dir / new_filename
            
            # Copy file to structured folder
            shutil.copy2(img_path, target_path)
            
            # Store mapping for the CSV
            csv_data.append([str(img_path), label, str(target_path)])
            copied_count += 1
            
            if copied_count % 100 == 0:
                print(f"Processed {copied_count} images...")

    # Write CSV mapping list for reference
    csv_file = dest_path / "data_mapping.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Original_Path", "Label", "New_Path"])
        writer.writerows(csv_data)
        
    print(f"Data preparation complete. Total images processed: {copied_count}")
    print(f"Dataset structured at: {dest_dir}")
    print(f"Mapping saved to: {csv_file}")

if __name__ == "__main__":
    # Source directory on the D: drive
    SOURCE_DIRECTORY = r"D:\S25_DRR\xeno"
    
    # Target directory in the current working directory
    TARGET_DIRECTORY = r"./dataset"
    
    prepare_data(SOURCE_DIRECTORY, TARGET_DIRECTORY)
