# Semantic Image Synthesis

A two-stage image-to-image pipeline that turns sketches, paintings, or anime-style scenes into realistic-style images through semantic segmentation and a Pix2Pix GAN.

## Overview

Mask2Former predicts a Cityscapes semantic map from an uploaded image. A Pix2Pix generator then translates the color-coded map into a 256×256 image. The Streamlit app displays the input, segmentation map, and generated result side by side.

## Pipeline

```text
Uploaded image → Mask2Former → 19-class color map → Pix2Pix → Generated scene
```

## Tech Stack

| Component | Details |
|---|---|
| Segmentation | Hugging Face Transformers, Mask2Former with Swin-Large |
| Image generation | PyTorch, Pix2Pix with a U-Net generator |
| Preprocessing | torchvision v2, Pillow, NumPy |
| App | Streamlit |
| Training | Jupyter / Google Colab notebook |

## Running the App

From this project directory:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Before launching, place a compatible trained generator checkpoint named `gen_pix2pix.pth.tar.final` in this directory, or update `PIX2PIX_CHECKPOINT_GEN` in `app.py`. This checkpoint is **not included** in the repository. The loader accepts a generator state dictionary directly or under `state_dict` / `model_state_dict`.

The segmentation processor and model (`facebook/mask2former-swin-large-cityscapes-semantic`) download from Hugging Face on first use. The app selects CUDA when available and otherwise runs on CPU. Upload a JPG or PNG and select **Generate Scene**.

## Training and Limitations

`final_project.ipynb` contains data preparation, semantic-map generation, Pix2Pix training, qualitative examples, and separate segmentation fine-tuning experiments that are not used by the app. Its Google Colab / Drive paths must be configured for your dataset and checkpoint locations. Training data and generator weights are not bundled.

The segmentation model targets Cityscapes street scenes; performance on stylized or unrelated images depends on segmentation quality. The example below demonstrates the original application, rather than a quantitative evaluation.

## Example

![Original application example](images/example.png)

## Files

| File | Description |
|---|---|
| `app.py` | Streamlit interface and two-stage inference pipeline |
| `final_project.ipynb` | Data preparation, training, and experimental evaluation |
| `images/example.png` | Original application screenshot |
| `requirements.txt` | App and notebook dependencies, without verified version pins |

---

> **Group project** — Tianze Yang and Yubo Xing, Georgetown University coursework.
