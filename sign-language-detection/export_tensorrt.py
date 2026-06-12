"""
Export sign-language-detection models to TensorRT engines.

Requirements:
    NVIDIA GPU with CUDA support
    TensorRT >= 8.0
    pycuda
    ultralytics >= 8.0
    PyTorch >= 2.0

Usage:
    python export_tensorrt.py                          # export both models (FP16)
    python export_tensorrt.py --yolo                   # export YOLO hand detector only
    python export_tensorrt.py --classifier             # export ResNet101 classifier only
    python export_tensorrt.py --int8                   # INT8 PTQ (uses sign_mnist_train.csv by default)
    python export_tensorrt.py --int8 --calib-csv path/to/sign_mnist_train.csv

Output files (placed next to this script):
    best.engine              -- TensorRT engine for YOLO hand detector
    resnet101.onnx           -- intermediate ONNX for ResNet101
    resnet101.engine         -- TensorRT engine for ResNet101 classifier
    resnet101_calib.cache    -- INT8 calibration cache (reused on subsequent runs)
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models

# --- Paths ---
YOLO_PT_PATH          = "best.pt"
YOLO_ENGINE_PATH      = "best.engine"
CLASSIFIER_PTH_PATH   = "best_sign_mnist_resnet_model_101.pth"
CLASSIFIER_ONNX_PATH  = "resnet101.onnx"
CLASSIFIER_ENGINE_PATH = "resnet101.engine"

# --- Model config (must match training) ---
IMG_SIZE_RESNET = 48
NUM_CLASSES     = 24
YOLO_IMG_SIZE   = 640


# ---------------------------------------------------------------------------
# INT8 calibrator
# ---------------------------------------------------------------------------

class SignMNISTCalibrator:
    """INT8 entropy calibrator for the ResNet101 Sign-MNIST classifier.

    Reads calibration images from the Sign-MNIST CSV format (same layout as
    sign_mnist_train.csv: one 'label' column + 784 pixel columns) and feeds
    them to TensorRT to compute per-layer activation statistics.  No retraining
    is required — this is pure post-training quantization (PTQ).

    A calibration cache is written after the first run so that subsequent
    engine builds skip the forward passes entirely.

    Args:
        csv_path:          Path to a Sign-MNIST CSV file used as calibration data.
        batch_size:        Number of images per calibration batch.
        num_calib_batches: How many batches to use (total = batch_size * num_calib_batches).
        cache_file:        Path where the TensorRT calibration cache is saved/loaded.
    """

    # Subclass the TRT calibrator at runtime (trt may not be importable on all machines)
    _base = None

    def __new__(cls, *args, **kwargs):
        import tensorrt as trt
        if cls._base is None:
            # Build the real subclass once we know trt is available
            cls._base = type(
                "_SignMNISTCalibratorImpl",
                (trt.IInt8EntropyCalibrator2,),
                {"__init__": lambda s: trt.IInt8EntropyCalibrator2.__init__(s)},
            )
        instance = object.__new__(cls)
        trt.IInt8EntropyCalibrator2.__init__(instance)
        return instance

    def __init__(self, csv_path, batch_size=32, num_calib_batches=16,
                 cache_file="resnet101_calib.cache"):
        import pandas as pd
        import pycuda.driver as cuda

        self.batch_size = batch_size
        self.cache_file = cache_file
        self.current_index = 0

        # Apply the same preprocessing pipeline used during inference
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE_RESNET, IMG_SIZE_RESNET)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        print(f"[Calibrator] Reading {csv_path} ...")
        df = pd.read_csv(csv_path)
        num_samples = min(len(df), num_calib_batches * batch_size)
        df = df.iloc[:num_samples]
        pixel_values = df.drop("label", axis=1).values  # shape: (N, 784)

        tensors = []
        for row in pixel_values:
            img = row.reshape(28, 28).astype(np.uint8)
            tensors.append(transform(img))              # (3, 48, 48)

        print(f"[Calibrator] Prepared {len(tensors)} calibration images "
              f"({len(tensors) // batch_size} batches of {batch_size}).")

        # Pre-build numpy batches; allocate a single GPU buffer reused each call
        self.batches = [
            np.ascontiguousarray(
                torch.stack(tensors[i: i + batch_size]).numpy(), dtype=np.float32
            )
            for i in range(0, len(tensors), batch_size)
        ]
        self.device_input = cuda.mem_alloc(self.batches[0].nbytes)

    # --- trt.IInt8EntropyCalibrator2 interface ---

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        """Return GPU pointer for the next calibration batch, or None when done."""
        if self.current_index >= len(self.batches):
            return None
        import pycuda.driver as cuda
        cuda.memcpy_htod(self.device_input, self.batches[self.current_index])
        self.current_index += 1
        return [int(self.device_input)]

    def read_calibration_cache(self):
        """Return cached calibration data if available, skipping forward passes."""
        if os.path.exists(self.cache_file):
            print(f"[Calibrator] Loading cache from {self.cache_file} (skipping forward passes).")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)
        print(f"[Calibrator] Cache saved to {self.cache_file}.")


# ---------------------------------------------------------------------------
# YOLO export
# ---------------------------------------------------------------------------

def export_yolo(use_fp16=True):
    """Export YOLO hand detector to a TensorRT engine via ultralytics."""
    from ultralytics import YOLO

    print(f"[YOLO] Loading {YOLO_PT_PATH} ...")
    model = YOLO(YOLO_PT_PATH)

    precision = "FP16" if use_fp16 else "FP32"
    print(f"[YOLO] Exporting to TensorRT engine ({precision}, imgsz={YOLO_IMG_SIZE}) ...")
    model.export(format="engine", half=use_fp16, imgsz=YOLO_IMG_SIZE)

    print(f"[YOLO] Engine saved to {YOLO_ENGINE_PATH}")


# ---------------------------------------------------------------------------
# ResNet101 export: PyTorch → ONNX → TensorRT engine
# ---------------------------------------------------------------------------

def export_classifier_onnx(device):
    """Export ResNet101 classifier from .pth to ONNX."""
    print(f"[Classifier] Loading {CLASSIFIER_PTH_PATH} ...")
    model = models.resnet101(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(CLASSIFIER_PTH_PATH, map_location=device))
    model.eval().to(device)

    dummy_input = torch.randn(1, 3, IMG_SIZE_RESNET, IMG_SIZE_RESNET, device=device)

    print(f"[Classifier] Exporting to ONNX: {CLASSIFIER_ONNX_PATH} ...")
    torch.onnx.export(
        model,
        dummy_input,
        CLASSIFIER_ONNX_PATH,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"[Classifier] ONNX saved to {CLASSIFIER_ONNX_PATH}")


def build_classifier_engine(use_fp16=True, use_int8=False, calibrator=None):
    """Build TensorRT engine from ONNX using the Python TRT API.

    Args:
        use_fp16:   Enable FP16 precision (requires GPU with FP16 support).
        use_int8:   Enable INT8 quantization (requires a calibrator with sample data).
        calibrator: trt.IInt8Calibrator instance — required when use_int8 is True.
    """
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder  = trt.Builder(TRT_LOGGER)
    network  = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser   = trt.OnnxParser(network, TRT_LOGGER)
    config   = builder.create_builder_config()

    # 1 GB workspace for layer fusion and algorithm selection
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    if use_fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("[Classifier] FP16 precision enabled.")

    if use_int8 and builder.platform_has_fast_int8:
        if calibrator is None:
            print("[Classifier] Warning: INT8 requested but no calibrator provided — skipping INT8.")
        else:
            config.set_flag(trt.BuilderFlag.INT8)
            config.int8_calibrator = calibrator
            print("[Classifier] INT8 quantization enabled.")

    print(f"[Classifier] Parsing ONNX: {CLASSIFIER_ONNX_PATH} ...")
    with open(CLASSIFIER_ONNX_PATH, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  [Parse Error] {parser.get_error(i)}")
            raise RuntimeError("ONNX parsing failed.")

    print("[Classifier] Building TensorRT engine (this may take several minutes) ...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed.")

    with open(CLASSIFIER_ENGINE_PATH, "wb") as f:
        f.write(serialized_engine)
    print(f"[Classifier] Engine saved to {CLASSIFIER_ENGINE_PATH}")


def export_classifier(use_fp16=True, use_int8=False, calib_csv=None):
    """Full pipeline: .pth → ONNX → TensorRT engine.

    When use_int8 is True, a SignMNISTCalibrator is built from calib_csv
    (falls back to sign_mnist_train.csv then sign_mnist_test.csv).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(CLASSIFIER_ONNX_PATH):
        export_classifier_onnx(device)
    else:
        print(f"[Classifier] ONNX already exists at {CLASSIFIER_ONNX_PATH}, skipping re-export.")

    calibrator = None
    if use_int8:
        # Resolve calibration CSV path
        candidates = [calib_csv, "sign_mnist_train.csv", "sign_mnist_test.csv"]
        csv_path = next((p for p in candidates if p and os.path.exists(p)), None)
        if csv_path is None:
            print("[Calibrator] Warning: no Sign-MNIST CSV found — INT8 will be skipped.\n"
                  "             Provide one with --calib-csv or place sign_mnist_train.csv next to this script.")
        else:
            calibrator = SignMNISTCalibrator(csv_path)

    build_classifier_engine(use_fp16=use_fp16, use_int8=use_int8, calibrator=calibrator)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Export sign-language-detection models to TensorRT engines."
    )
    parser.add_argument("--yolo",       action="store_true", help="Export YOLO hand detector")
    parser.add_argument("--classifier", action="store_true", help="Export ResNet101 classifier")
    parser.add_argument("--fp16",       action="store_true", default=True, help="Enable FP16 (default: True)")
    parser.add_argument("--int8",       action="store_true", help="Enable INT8 PTQ (no retraining needed)")
    parser.add_argument("--calib-csv",  type=str, default=None,
                        help="Sign-MNIST CSV for INT8 calibration (default: sign_mnist_train.csv)")
    args = parser.parse_args()

    # Default: export both if neither flag is specified
    if not args.yolo and not args.classifier:
        args.yolo       = True
        args.classifier = True

    if not torch.cuda.is_available():
        print("[Error] No CUDA-capable GPU detected. TensorRT export requires an NVIDIA GPU.")
        return

    if args.yolo:
        export_yolo(use_fp16=args.fp16)

    if args.classifier:
        export_classifier(use_fp16=args.fp16, use_int8=args.int8, calib_csv=args.calib_csv)

    print("\n[Done] All requested engines have been exported.")
    print("       Run the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
