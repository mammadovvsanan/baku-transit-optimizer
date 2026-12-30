"""
Faza 2 - Addim 1: Data Endirme ve EDA (Exploratory Data Analysis)
Dataset: Edge-AI Traffic Vehicle Detection (UA-DETRAC, YOLO formatinda)
Menbe: https://huggingface.co/datasets/thundarstrom/traffic-vehicle-detection

Bu skript:
1. Dataseti Hugging Face-den endirir
2. Qovluq strukturunu yoxlayir
3. Sinif balansini (car/bus/truck/van) analiz edir
4. Bir nece numune sekli bounding box-larla gosterir
5. Netice qrafiklerini yaddasa saxlayir (outputs/eda_plots/)
"""

import os
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import cv2

# --------------------------------------------------------------------------
# 1. DATASETI ENDIR
# --------------------------------------------------------------------------
# pip install huggingface_hub  (terminalda bir defe isle salinmalidir)

from huggingface_hub import snapshot_download

DATASET_DIR = "data/traffic_vehicle_detection"

print("Dataset endirilir (ilk defe bir nece deqiqe cekə bilər)...")
local_path = snapshot_download(
    repo_id="thundarstrom/traffic-vehicle-detection",
    repo_type="dataset",
    local_dir=DATASET_DIR,
)
print(f"Dataset endirildi: {local_path}")

# --------------------------------------------------------------------------
# 2. QOVLUQ STRUKTURUNU YOXLA
# --------------------------------------------------------------------------
data_root = Path(DATASET_DIR)

print("\n--- Qovluq strukturu ---")
for item in sorted(data_root.rglob("*"))[:30]:
    print(item.relative_to(data_root))

# Beklenen struktur (adətən):
#   train/images/*.jpg  train/labels/*.txt
#   valid/images/*.jpg  valid/labels/*.txt
#   test/images/*.jpg   test/labels/*.txt
# Qovluq adlari fərqli ola bilər - yuxaridaki ciktidan tesdiqle ve
# asagidaki SPLIT_DIRS-i ona uygun duzelt.

SPLIT_DIRS = {
    "train": data_root / "train",
    "valid": data_root / "valid",
    "test": data_root / "test",
}

CLASS_NAMES = {0: "bus", 1: "car", 2: "truck", 3: "van"}

# --------------------------------------------------------------------------
# 3. SINIF BALANSINI ANALIZ ET
# --------------------------------------------------------------------------
def count_classes_in_split(labels_dir: Path) -> Counter:
    """Bir split-in butun .txt etiket fayllarini oxuyub sinif sayini cixarir."""
    counter = Counter()
    if not labels_dir.exists():
        print(f"XEBERDARLIQ: {labels_dir} tapilmadi, atlanilir.")
        return counter

    for label_file in labels_dir.glob("*.txt"):
        with open(label_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls_id = int(parts[0])
                counter[cls_id] += 1
    return counter


print("\n--- Sinif balansi hesablanir ---")
split_counts = {}
for split_name, split_path in SPLIT_DIRS.items():
    labels_dir = split_path / "labels"
    counts = count_classes_in_split(labels_dir)
    split_counts[split_name] = counts
    print(f"\n{split_name.upper()}:")
    for cls_id, cnt in sorted(counts.items()):
        cls_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        print(f"  {cls_name:10s}: {cnt:,}")

# --------------------------------------------------------------------------
# 4. QRAFIK: SINIF BALANSI (butun splitler birlikde)
# --------------------------------------------------------------------------
output_plots = Path("outputs/eda_plots")
output_plots.mkdir(parents=True, exist_ok=True)

total_counts = Counter()
for counts in split_counts.values():
    total_counts.update(counts)

labels = [CLASS_NAMES.get(k, str(k)) for k in sorted(total_counts.keys())]
values = [total_counts[k] for k in sorted(total_counts.keys())]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, values, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
plt.title("Sinif Balansi - Butun Dataset (UA-DETRAC, YOLO format)")
plt.ylabel("Bounding Box Sayi")
plt.xlabel("Sinif")
for bar, val in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,}",
              ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(output_plots / "class_balance.png", dpi=150)
print(f"\nQrafik saxlanildi: {output_plots / 'class_balance.png'}")

# --------------------------------------------------------------------------
# 5. HER SPLIT UCUN SEKIL SAYI
# --------------------------------------------------------------------------
image_counts = {}
for split_name, split_path in SPLIT_DIRS.items():
    images_dir = split_path / "images"
    if images_dir.exists():
        n_images = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.png")))
        image_counts[split_name] = n_images
    else:
        image_counts[split_name] = 0

print("\n--- Sekil sayi (split-ler uzre) ---")
for split_name, n in image_counts.items():
    print(f"{split_name}: {n:,} sekil")

plt.figure(figsize=(6, 4))
plt.bar(image_counts.keys(), image_counts.values(), color="#4C72B0")
plt.title("Sekil Sayi - Train / Valid / Test")
plt.ylabel("Sekil Sayi")
plt.tight_layout()
plt.savefig(output_plots / "split_sizes.png", dpi=150)
print(f"Qrafik saxlanildi: {output_plots / 'split_sizes.png'}")

# --------------------------------------------------------------------------
# 6. NUMUNE SEKILLERI BOUNDING BOX-LARLA GOSTER
# --------------------------------------------------------------------------
def draw_yolo_boxes(image_path: Path, label_path: Path, class_names: dict):
    """Bir sekli, uzerine YOLO-format bounding box-lari cekilmis sekilde qaytarir."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    h, w = img.shape[:2]

    if label_path.exists():
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id, x_c, y_c, bw, bh = parts
                cls_id = int(cls_id)
                x_c, y_c, bw, bh = map(float, (x_c, y_c, bw, bh))

                x1 = int((x_c - bw / 2) * w)
                y1 = int((y_c - bh / 2) * h)
                x2 = int((x_c + bw / 2) * w)
                y2 = int((y_c + bh / 2) * h)

                color = (0, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                label_text = class_names.get(cls_id, str(cls_id))
                cv2.putText(img, label_text, (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


train_images_dir = SPLIT_DIRS["train"] / "images"
train_labels_dir = SPLIT_DIRS["train"] / "labels"

if train_images_dir.exists():
    sample_images = sorted(train_images_dir.glob("*.jpg"))[:6]
    if sample_images:
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for ax, img_path in zip(axes.flat, sample_images):
            label_path = train_labels_dir / (img_path.stem + ".txt")
            annotated = draw_yolo_boxes(img_path, label_path, CLASS_NAMES)
            if annotated is not None:
                ax.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                ax.set_title(img_path.name, fontsize=8)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(output_plots / "sample_annotated_images.png", dpi=150)
        print(f"Qrafik saxlanildi: {output_plots / 'sample_annotated_images.png'}")
    else:
        print("XEBERDARLIQ: train/images qovluğunda sekil tapilmadi.")

print("\n=== EDA TAMAMLANDI ===")
print(f"Butun ciktilar burada: {output_plots.resolve()}")