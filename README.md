<p align="center">
  <h1 align="center">🎯 YOLOv8 Custom Object Detector</h1>
  <p align="center">
    An end-to-end pipeline for training a custom YOLOv8 object detection model on <strong>your own dataset</strong> — from raw images to a mobile-ready TFLite model, all inside Google Colab.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-blue?style=for-the-badge&logo=yolo" alt="YOLOv8"/>
  <img src="https://img.shields.io/badge/Python-3.10+-yellow?style=for-the-badge&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/TFLite-INT8-orange?style=for-the-badge&logo=tensorflow" alt="TFLite"/>
  <img src="https://img.shields.io/badge/Google%20Colab-Ready-green?style=for-the-badge&logo=googlecolab" alt="Colab"/>
</p>

---

## 📌 About

Training a custom object detection model usually involves juggling datasets, configs, training scripts, and export tools across different environments. **This project wraps the entire workflow into a single, easy-to-follow script** that runs on Google Colab's free GPU.

Bring your own labeled images — detect anything you want: products, animals, vehicles, defects, PPE, or any custom objects.

---

## ✨ Features

- **Zero setup** — runs entirely on Google Colab with free GPU
- **Automated data pipeline** — extracts, validates, and splits your dataset
- **Handles mismatches** — skips images with missing labels instead of crashing
- **Reproducible splits** — seeded shuffling ensures consistent train/val/test sets
- **One-click training** — fine-tunes YOLOv8n with sensible defaults
- **Custom inference** — upload any photo and see detections instantly
- **Mobile export** — converts to TFLite with INT8 quantization for edge deployment
- **Drive integration** — auto-saves weights and results to Google Drive

---

## 🏗️ Pipeline Overview

```mermaid
flowchart LR
    A["📦 Your Data\n(ZIP archives)"] --> B["🔓 Extract\nImages + Labels"]
    B --> C["✅ Validate\nMatching pairs"]
    C --> D["✂️ Split\n70 / 20 / 10"]
    D --> E["📝 data.yaml\nConfig"]
    E --> F["🏋️ Train\nYOLOv8n"]
    F --> G["📊 Evaluate\nTest inference"]
    G --> H["📱 Export\nTFLite INT8"]

    style A fill:#4a90d9,color:#fff
    style F fill:#e74c3c,color:#fff
    style H fill:#27ae60,color:#fff
```

---

## 📂 Project Structure

```
yolov8-custom-object-detector/
│
├── dividing_data.py        # Full pipeline script (Colab notebook export)
├── data.yaml               # YOLOv8 dataset config (generated)
├── README.md
│
├── data/                   # Generated after running the script
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
│
└── weights/                # Trained model weights
    ├── best.pt             # PyTorch weights
    └── best_int8.tflite    # TFLite INT8 quantized
```

---

## ⚙️ How It Works

### Data Preparation

```mermaid
flowchart TD
    subgraph INPUT["📥 Your Input"]
        Z1["labels.zip\n(YOLO .txt files)"]
        Z2["images.zip\n(.jpg / .png)"]
    end

    subgraph PREP["🔧 Automated Preparation"]
        E1["Extract labels"]
        E2["Extract images"]
        V["Validate matching\nimage ↔ label pairs"]
        S["Shuffle & split\n(seed = 42)"]
    end

    subgraph SPLIT["✂️ Dataset Split"]
        TR["Train — 70%"]
        VA["Val — 20%"]
        TE["Test — 10%"]
    end

    Z1 --> E1
    Z2 --> E2
    E1 --> V
    E2 --> V
    V --> S
    S --> TR
    S --> VA
    S --> TE

    style INPUT fill:#3498db,color:#fff
    style PREP fill:#f39c12,color:#fff
    style SPLIT fill:#2ecc71,color:#fff
```

### Training & Deployment

```mermaid
flowchart TD
    subgraph TRAIN["🏋️ Training"]
        M["YOLOv8n\n(pretrained on COCO)"]
        T["Fine-tune on\nyour dataset"]
        W["best.pt"]
    end

    subgraph EVAL["📊 Evaluation"]
        TI["Test set inference"]
        CI["Custom image\ninference"]
    end

    subgraph DEPLOY["📱 Deployment"]
        EX["Export to TFLite\nINT8 quantization"]
        DL["Download model"]
    end

    M --> T --> W
    W --> TI
    W --> CI
    W --> EX --> DL

    style TRAIN fill:#e74c3c,color:#fff
    style EVAL fill:#9b59b6,color:#fff
    style DEPLOY fill:#27ae60,color:#fff
```

---

## 🚀 Quick Start

### 1. Label your data

Use a free labeling tool to annotate your images in **YOLO format**:
- [Roboflow](https://roboflow.com/) (recommended — also handles augmentation)
- [LabelImg](https://github.com/heartexlabs/labelImg)
- [CVAT](https://www.cvat.ai/)

Each label `.txt` file should have one line per object:
```
<class_id> <x_center> <y_center> <width> <height>
```
All coordinates are **normalized** (0.0 – 1.0) relative to image dimensions.

### 2. Pack your data

Create two ZIP files:
- **`labels.zip`** — all your `.txt` annotation files
- **`images.zip`** — all your corresponding images (`.jpg` / `.png`)

> **Important:** Each image must have a label file with the **same base name** (e.g., `photo_001.jpg` ↔ `photo_001.txt`).

### 3. Update `data.yaml`

Edit the `names` section in the script to match **your** classes:

```yaml
names:
  0: your_class_1
  1: your_class_2
  2: your_class_3
```

### 4. Run in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1KxE063vjRUevC08Mv1pmRBK5Fq_OvqmE)

Upload your ZIPs when prompted and let the script handle the rest. It will:

1. ✅ Extract & validate your dataset
2. ✂️ Split into train (70%) / val (20%) / test (10%)
3. 🏋️ Train YOLOv8n for 100 epochs on Colab's free GPU
4. 📊 Run inference on test images + any custom photo you upload
5. 📱 Export to TFLite INT8 for mobile/edge deployment
6. 💾 Save everything to Google Drive

### 5. Download your model

After training, two model files are automatically downloaded:

| File | Use Case |
|------|----------|
| `best.pt` | Full PyTorch model for server/desktop inference |
| `best_int8.tflite` | Lightweight INT8 model for mobile/edge devices |

---

## 🧪 Training Configuration

| Parameter     | Value            | Customizable? |
|---------------|------------------|---------------|
| Base Model    | YOLOv8n (nano)   | ✅ Change to s/m/l/x for accuracy |
| Epochs        | 100              | ✅ |
| Image Size    | 640 × 640        | ✅ |
| Batch Size    | 16               | ✅ |
| Confidence    | 0.25             | ✅ |
| Train Split   | 70%              | ✅ |
| Val Split     | 20%              | ✅ |
| Test Split    | 10%              | ✅ |
| Export Format  | TFLite INT8     | ✅ Can also export to ONNX, CoreML, etc. |

---

## 📱 Deployment Options

The exported TFLite model can be integrated into:

| Platform | Integration |
|----------|-------------|
| **Android** | [ML Kit](https://developers.google.com/ml-kit) or TFLite Interpreter |
| **iOS** | TFLite Swift / Obj-C API |
| **Raspberry Pi** | TFLite Python runtime |
| **Coral TPU** | Edge TPU delegate |
| **Web** | [TensorFlow.js](https://www.tensorflow.org/js) (convert from TFLite) |

---

## 🛠️ Tech Stack

- **[Ultralytics YOLOv8](https://docs.ultralytics.com/)** — State-of-the-art object detection
- **[Google Colab](https://colab.research.google.com/)** — Free cloud GPU for training
- **[TensorFlow Lite](https://www.tensorflow.org/lite)** — Optimized mobile inference
- **Python 3.10+**

---

## 💡 Tips

- **More data = better results.** Aim for at least 100–200 images per class.
- **Use augmentation** (Roboflow makes this easy) to boost performance with small datasets.
- **Upgrade the model** from `yolov8n` to `yolov8s` or `yolov8m` if accuracy matters more than speed.
- **Lower confidence** (`conf=0.15`) if the model is missing objects; raise it (`conf=0.5`) if you see too many false positives.

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built for anyone who wants to train a custom object detector — no ML expertise required.
</p>
