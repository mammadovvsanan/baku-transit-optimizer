"""
Faza 2 - Addim 2: Train setini Train/Valid olaraq bolmek
Sebeb: dataset-de hazir 'valid' qovluğu yoxdur (bos idi),
       amma data.yaml 'val: valid/images' gozleyir.

Bu skript:
1. train/images ve train/labels-den tesadufi 15% seçir
2. Onlari valid/images ve valid/labels-e KOCURUR (move, kopya yox)
3. Netice olaraq hem train, hem valid qovluqlari dolu olur
"""

import random
import shutil
from pathlib import Path

random.seed(42)  # Netice her defe eyni olsun deye (reproducibility)

DATA_ROOT = Path("data/traffic_vehicle_detection")
VAL_RATIO = 0.15  # 15% validasiya ucun ayrilir

train_images_dir = DATA_ROOT / "train" / "images"
train_labels_dir = DATA_ROOT / "train" / "labels"

valid_images_dir = DATA_ROOT / "valid" / "images"
valid_labels_dir = DATA_ROOT / "valid" / "labels"

valid_images_dir.mkdir(parents=True, exist_ok=True)
valid_labels_dir.mkdir(parents=True, exist_ok=True)

# Butun train sekillerini tap
all_images = sorted(train_images_dir.glob("*.jpg")) + sorted(train_images_dir.glob("*.png"))
print(f"Umumi train sekli: {len(all_images)}")

# Tesadufi qaristir ve 15%-i sec
random.shuffle(all_images)
n_valid = int(len(all_images) * VAL_RATIO)
valid_images = all_images[:n_valid]

print(f"Valid-e kocurulecek sekil sayi: {len(valid_images)}")

moved_count = 0
missing_labels = 0

for img_path in valid_images:
    label_path = train_labels_dir / (img_path.stem + ".txt")

    # Sekli kocur
    shutil.move(str(img_path), str(valid_images_dir / img_path.name))

    # Etiketi de kocur (varsa)
    if label_path.exists():
        shutil.move(str(label_path), str(valid_labels_dir / label_path.name))
        moved_count += 1
    else:
        missing_labels += 1

print(f"\nTamamlandi: {moved_count} sekil+etiket cutu valid-e kocuruldu.")
if missing_labels:
    print(f"XEBERDARLIQ: {missing_labels} sekilin etiket faili tapilmadi (etiketsiz kocuruldu).")

# Yekun sayları göstər
remaining_train = len(list(train_images_dir.glob("*.jpg"))) + len(list(train_images_dir.glob("*.png")))
new_valid = len(list(valid_images_dir.glob("*.jpg"))) + len(list(valid_images_dir.glob("*.png")))

print(f"\n--- Yekun ---")
print(f"Train: {remaining_train} sekil")
print(f"Valid: {new_valid} sekil")