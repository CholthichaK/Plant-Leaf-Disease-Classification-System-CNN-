import os
import shutil
import random

SOURCE_DIR = r"C:\Users\Acer\Documents\BSC231\PlantVillage"
TARGET_DIR = r"PlantVillage_Split2"
TRAIN_RATIO = 0.8

os.makedirs(TARGET_DIR, exist_ok=True)

for class_name in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_name)

    # Skip if not a directory
    if not os.path.isdir(class_path):
        continue

    # Get only image files
    images = [
        f for f in os.listdir(class_path)
        if os.path.isfile(os.path.join(class_path, f))
        and f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]

    random.shuffle(images)

    split_index = int(len(images) * TRAIN_RATIO)
    train_images = images[:split_index]
    val_images = images[split_index:]

    train_class_dir = os.path.join(TARGET_DIR, "train", class_name)
    val_class_dir = os.path.join(TARGET_DIR, "val", class_name)

    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(val_class_dir, exist_ok=True)

    for img in train_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(train_class_dir, img)
        )

    for img in val_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(val_class_dir, img)
        )

    print(f"{class_name}: {len(train_images)} train / {len(val_images)} val")

print("✅ Dataset successfully split into train and validation sets.")
