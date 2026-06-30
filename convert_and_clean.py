import os
from pathlib import Path
from PIL import Image
# pyrefly: ignore [missing-import]
import pillow_heif
import shutil

# Register HEIF opener with Pillow
pillow_heif.register_heif_opener()

def process_folder(folder_path):
    print(f"Processing folder: {folder_path}")
    path = Path(folder_path)
    if not path.exists():
        print(f"Path {folder_path} does not exist.")
        return

    # If this is the screen folder and there's a nested 'screen' folder, move files up
    nested_screen = path / "screen"
    if nested_screen.exists() and nested_screen.is_dir():
        for file in nested_screen.iterdir():
            if file.is_file():
                shutil.move(str(file), str(path / file.name))
        try:
            nested_screen.rmdir()
            print(f"Moved files from nested {nested_screen} to {path}")
        except Exception as e:
            print(f"Could not remove nested folder {nested_screen}: {e}")

    # Process all files
    for file in list(path.iterdir()):
        if not file.is_file():
            continue
            
        ext = file.suffix.lower()
        if ext == '.mp4':
            print(f"Removing video: {file.name}")
            file.unlink()
        elif ext == '.heic':
            try:
                img = Image.open(file)
                # Convert to RGB to save as JPG
                img = img.convert("RGB")
                new_file = file.with_suffix('.jpg')
                img.save(new_file, "JPEG")
                print(f"Converted {file.name} to {new_file.name}")
                file.unlink()
            except Exception as e:
                print(f"Error converting {file.name}: {e}")

if __name__ == '__main__':
    dataset_dir = Path(r"c:\Users\91981\my projects\assignment\dataset")
    process_folder(dataset_dir / "real")
    process_folder(dataset_dir / "screen")
    print("Done processing dataset.")
