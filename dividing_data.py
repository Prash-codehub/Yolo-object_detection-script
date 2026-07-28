# -*- coding: utf-8 -*-
"""Grocery Object Detection — Data Prep, Training & Inference (YOLOv8)

Originally developed in Google Colab.
https://colab.research.google.com/drive/1KxE063vjRUevC08Mv1pmRBK5Fq_OvqmE
"""

# ──────────────────────────────────────────────
# 1. Imports
# ──────────────────────────────────────────────
import os
import random
import shutil
import zipfile

from google.colab import drive, files

# ──────────────────────────────────────────────
# 2. Upload & extract labels
# ──────────────────────────────────────────────
uploaded = files.upload()

with zipfile.ZipFile('labels_my-project-name_2026-07-07-02-50-57.zip', 'r') as zip_ref:
    zip_ref.extractall('dataset')

print("Labels extracted!")

# ──────────────────────────────────────────────
# 3. Upload & extract images
# ──────────────────────────────────────────────
files.upload()

with zipfile.ZipFile('photo.zip', 'r') as zip_ref:
    zip_ref.extractall('images')

print("Images extracted!")

# ──────────────────────────────────────────────
# 4. Verify dataset contents
# ──────────────────────────────────────────────
for root, dirs, file_list in os.walk("images"):
    print(root)
    print("Files:", len(file_list))
    if file_list:
        print(file_list[:10])

labels = set(
    os.path.splitext(f)[0]
    for f in os.listdir("dataset")
    if f.endswith(".txt")
)

images = set(
    os.path.splitext(f)[0]
    for f in os.listdir("images/photo")
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
)

print(f"Labels: {len(labels)}")
print(f"Images: {len(images)}")
print(f"Matching: {len(labels & images)}")

# Inspect a sample label
for f in os.listdir("dataset"):
    print(f)

with open("dataset/20260707_124316.txt", "r") as f:
    print(f.read())

# List all class IDs present in the labels
classes = set()
for file in os.listdir("dataset"):
    if file.endswith(".txt"):
        with open(os.path.join("dataset", file)) as f:
            for line in f:
                if line.strip():
                    classes.add(int(line.split()[0]))

print("Class IDs:", sorted(classes))

# ──────────────────────────────────────────────
# 5. Split into train / val / test (70/20/10)
# ──────────────────────────────────────────────
for split in ["train", "val", "test"]:
    os.makedirs(f"data/{split}/images", exist_ok=True)
    os.makedirs(f"data/{split}/labels", exist_ok=True)

all_images = [
    f for f in os.listdir("images/photo")
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

random.seed(42)
random.shuffle(all_images)

n = len(all_images)
splits = {
    "train": all_images[:int(0.7 * n)],
    "val":   all_images[int(0.7 * n):int(0.9 * n)],
    "test":  all_images[int(0.9 * n):],
}

skipped = 0
for split, img_list in splits.items():
    for img in img_list:
        base = os.path.splitext(img)[0]
        label = base + ".txt"
        label_path = f"dataset/{label}"

        if not os.path.exists(label_path):
            print(f"⚠ Skipping {img} — no matching label")
            skipped += 1
            continue

        shutil.copy(f"images/photo/{img}", f"data/{split}/images/{img}")
        shutil.copy(label_path, f"data/{split}/labels/{label}")

print(f"\nDataset split completed! ({skipped} images skipped)")

for split in ["train", "val", "test"]:
    print(f"  {split}: "
          f"{len(os.listdir(f'data/{split}/images'))} images, "
          f"{len(os.listdir(f'data/{split}/labels'))} labels")

# ──────────────────────────────────────────────
# 6. Create data.yaml
# ──────────────────────────────────────────────
data_yaml = """\
path: /content/data

train: train/images
val: val/images
test: test/images

names:
  0: bhujiya
  1: dorito
  2: maggie_masala
"""

with open("data.yaml", "w") as f:
    f.write(data_yaml)

print("data.yaml written!")

# ──────────────────────────────────────────────
# 7. Save to Google Drive
# ──────────────────────────────────────────────
drive.mount('/content/drive')

!cp -r data /content/drive/MyDrive/grocery_dataset
!cp data.yaml /content/drive/MyDrive/

# ──────────────────────────────────────────────
# 8. Train YOLOv8
# ──────────────────────────────────────────────
!pip install ultralytics

from ultralytics import YOLO

model = YOLO("yolov8n.pt")
print("YOLOv8n loaded successfully")

!yolo detect train \
    data=data.yaml \
    model=yolov8n.pt \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    project=/content/drive/MyDrive/yolo_training \
    name=grocery_detector

# ──────────────────────────────────────────────
# 9. View training results
# ──────────────────────────────────────────────
from PIL import Image
import matplotlib.pyplot as plt

img = Image.open('/content/drive/MyDrive/yolo_training/grocery_detector/results.png')
plt.figure(figsize=(12, 8))
plt.imshow(img)
plt.axis('off')
plt.show()

# ──────────────────────────────────────────────
# 10. Run inference on test set
# ──────────────────────────────────────────────
BEST_WEIGHTS = '/content/drive/MyDrive/yolo_training/grocery_detector/weights/best.pt'

model = YOLO(BEST_WEIGHTS)

results = model.predict(source='data/test/images', conf=0.25, save=True)
print("Test predictions saved to:", results[0].save_dir)

# ──────────────────────────────────────────────
# 11. Run inference on a custom photo
# ──────────────────────────────────────────────
uploaded = files.upload()
custom_filename = list(uploaded.keys())[0]
print(f"Uploaded: {custom_filename}")

results = model.predict(source=custom_filename, conf=0.25, save=True)

save_dir = results[0].save_dir
pred_files = os.listdir(save_dir)
print(f"Prediction saved to: {save_dir}")

img = Image.open(os.path.join(save_dir, pred_files[0]))
plt.figure(figsize=(8, 8))
plt.imshow(img)
plt.axis('off')
plt.show()

# ──────────────────────────────────────────────
# 12. Export to TensorFlow Lite (INT8)
# ──────────────────────────────────────────────
!yolo export \
    model={BEST_WEIGHTS} \
    format=tflite \
    int8=True

!ls /content/drive/MyDrive/yolo_training/grocery_detector/weights

# ──────────────────────────────────────────────
# 13. Download model files
# ──────────────────────────────────────────────
files.download('/content/drive/MyDrive/yolo_training/grocery_detector/weights/best_int8.tflite')
files.download(BEST_WEIGHTS)