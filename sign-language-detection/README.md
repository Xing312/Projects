# Real-Time Sign Language Detection

A two-stage computer vision pipeline for real-time ASL hand gesture recognition (A–Y), deployed as an interactive webcam application.

## Overview

The system detects hands in a live video stream using a fine-tuned YOLOv8 model, crops each detection, and classifies the ASL letter using a fine-tuned ResNet model. Both stages run end-to-end in a single Streamlit app.

## Pipeline

```
Webcam frame
    │
    ▼
YOLOv8 (hand detection)  ──→  bounding box per hand
    │
    ▼
Crop + preprocess (48×48, grayscale→3ch, ImageNet normalize)
    │
    ▼
ResNet (24-class classifier)  ──→  letter + confidence score
    │
    ▼
Annotated frame rendered in Streamlit
```

## Results

- **99% test accuracy** on Sign Language MNIST (24-class, 30K+ labeled images)
- **3× inference speedup** via TensorRT optimization and INT8 quantization over baseline PyTorch
- Data augmentation pipeline (rotation, brightness, scaling) expanded effective training samples by ~3×

## Tech Stack

| Component | Details |
|---|---|
| Hand detection | YOLOv8 fine-tuned on Kaggle Hand Detection dataset |
| Classification | ResNet fine-tuned on Sign Language MNIST (24 classes, A–Y excl. J/Z) |
| Optimization | TensorRT, INT8 quantization |
| App | Streamlit + OpenCV webcam capture |

## Running the App

```bash
pip install streamlit ultralytics torch torchvision opencv-python
streamlit run app.py
```

The app loads the YOLO weights and ResNet classifier at startup. Check the webcam box to begin live inference.

## Files

| File | Description |
|---|---|
| `app.py` | Streamlit app — loads models, captures webcam frames, runs both inference stages |
| `Preprocessing.ipynb` | Data augmentation, resizing, train/val/test split |
| `hand_signal.ipynb` | YOLO fine-tuning and ResNet training/evaluation |

---

> **Group project** — completed as part of Georgetown coursework (Mini Project 3) with a team of 3.
