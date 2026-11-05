# app.py
import streamlit as st
from PIL import Image
import torch
import torchvision.transforms.v2 as transforms
import numpy as np
import os
import requests # For potential URL loading if needed later
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
import io # To handle uploaded file bytes
import torch.nn as nn

# --- Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIX2PIX_CHECKPOINT_GEN = "./gen_pix2pix.pth.tar.final" # CHANGE THIS
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
SEGMENTATION_MODEL_NAME = "facebook/mask2former-swin-large-cityscapes-semantic"
NUM_CITYSCAPES_CLASSES = 19
GAN_INPUT_SIZE = 256 # The input size your Pix2Pix GAN was trained on

st.set_page_config(layout="wide")


@st.cache_resource # Load models only once
def load_segmentation_model(model_name):
    print(f"Loading segmentation processor for {model_name}...")
    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
        print(f"Loading segmentation model {model_name}...")
        model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name)
        model.to(DEVICE)
        model.eval()
        print("Segmentation model loaded successfully.")
        return processor, model
    except Exception as e:
        st.error(f"Error loading segmentation model '{model_name}': {e}")
        return None, None

class UNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, down=True, act="relu", use_dropout=False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False, padding_mode="reflect")
            if down
            else nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU() if act == "relu" else nn.LeakyReLU(0.2),
        )
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(0.5)
    def forward(self, x):
        x = self.conv(x)
        return self.dropout(x) if self.use_dropout else x

class Generator(nn.Module): # Pix2Pix Generator
     def __init__(self, in_channels=3, out_channels=3, features=128):
         super().__init__()
         self.initial_down = nn.Sequential(
             nn.Conv2d(in_channels, features, 4, 2, 1, padding_mode="reflect"),
             nn.LeakyReLU(0.2),
         ); self.down1 = UNetBlock(features, features * 2, down=True, act="leaky")
         self.down2 = UNetBlock(features * 2, features * 4, down=True, act="leaky")
         self.down3 = UNetBlock(features * 4, features * 8, down=True, act="leaky")
         self.down4 = UNetBlock(features * 8, features * 8, down=True, act="leaky")
         self.down5 = UNetBlock(features * 8, features * 8, down=True, act="leaky")
         self.down6 = UNetBlock(features * 8, features * 8, down=True, act="leaky")
         self.bottleneck = nn.Sequential(
             nn.Conv2d(features * 8, features * 8, 4, 2, 1, padding_mode="reflect"), nn.ReLU(),
         ); self.up1 = UNetBlock(features * 8, features * 8, down=False, act="relu", use_dropout=True)
         self.up2 = UNetBlock(features * 8 * 2, features * 8, down=False, act="relu", use_dropout=True)
         self.up3 = UNetBlock(features * 8 * 2, features * 8, down=False, act="relu", use_dropout=True)
         self.up4 = UNetBlock(features * 8 * 2, features * 8, down=False, act="relu")
         self.up5 = UNetBlock(features * 8 * 2, features * 4, down=False, act="relu")
         self.up6 = UNetBlock(features * 4 * 2, features * 2, down=False, act="relu")
         self.up7 = UNetBlock(features * 2 * 2, features, down=False, act="relu")
         self.final_up = nn.Sequential(
             nn.ConvTranspose2d(features * 2, out_channels, kernel_size=4, stride=2, padding=1), nn.Tanh(),
         )
     def forward(self, x):
         d1 = self.initial_down(x); d2 = self.down1(d1); d3 = self.down2(d2); d4 = self.down3(d3)
         d5 = self.down4(d4); d6 = self.down5(d5); d7 = self.down6(d6); bottleneck = self.bottleneck(d7)
         up1 = self.up1(bottleneck); up2 = self.up2(torch.cat([up1, d7], 1)); up3 = self.up3(torch.cat([up2, d6], 1))
         up4 = self.up4(torch.cat([up3, d5], 1)); up5 = self.up5(torch.cat([up4, d4], 1)); up6 = self.up6(torch.cat([up5, d3], 1))
         up7 = self.up7(torch.cat([up6, d2], 1)); return self.final_up(torch.cat([up7, d1], 1))


@st.cache_resource
def load_pix2pix_generator(checkpoint_path):
    print("Loading Pix2Pix Generator...")
    model = Generator(in_channels=3, out_channels=3).to(DEVICE)
    try:
        # Load state dict directly (simpler for inference)
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        # Adjust key if needed (sometimes it's just state_dict, sometimes model_state_dict)
        if 'state_dict' in checkpoint:
             model.load_state_dict(checkpoint['state_dict'])
        elif 'model_state_dict' in checkpoint:
             model.load_state_dict(checkpoint['model_state_dict'])
        else:
             model.load_state_dict(checkpoint) # Assume it's just the state_dict
        print("Pix2Pix Generator loaded successfully.")
    except FileNotFoundError:
        st.error(f"Pix2Pix Generator checkpoint not found at {checkpoint_path}")
        return None
    except Exception as e:
        st.error(f"Error loading Pix2Pix Generator checkpoint: {e}")
        return None
    model.eval()
    return model

# --- Load models ---
seg_processor, seg_model = load_segmentation_model(SEGMENTATION_MODEL_NAME)
pix2pix_generator = load_pix2pix_generator(PIX2PIX_CHECKPOINT_GEN)

# --- Helper Functions & Palette ---
cityscapes_palette_trainids = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153],
    [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
    [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70],
    [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32]
], dtype=np.uint8)
vis_palette = np.zeros((19, 3), dtype=np.uint8); vis_palette[0:19,:] = cityscapes_palette_trainids

def index_map_to_rgb(index_map, palette):
    if isinstance(index_map, torch.Tensor): index_map = index_map.cpu().numpy()
    index_map = index_map.astype(np.int64); index_map = np.clip(index_map, 0, len(palette) - 1)
    rgb_map = palette[index_map]; return Image.fromarray(rgb_map.astype(np.uint8))

# Preprocessing for the Pix2Pix GAN input map (Color Map -> Tensor [-1, 1])
preprocess_gan_input = transforms.Compose([
    transforms.Resize((GAN_INPUT_SIZE, GAN_INPUT_SIZE), interpolation=transforms.InterpolationMode.NEAREST), # NEAREST for map
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def postprocess_gan_output(img_tensor):
    # Denormalize from [-1, 1] to [0, 1] and convert to PIL
    img_tensor = (img_tensor * 0.5 + 0.5).clamp(0, 1).cpu()
    return transforms.functional.to_pil_image(img_tensor)

# --- Streamlit App UI ---
st.title("Painting/Image to Realistic Scene")
st.write("Upload an image, segment it using Mask2Former (Cityscapes), then generate a realistic image using Pix2Pix.")

uploaded_file = st.file_uploader("Choose an image (photo, painting, sketch)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load image bytes and convert to PIL
    bytes_data = uploaded_file.getvalue()
    input_image_pil = Image.open(io.BytesIO(bytes_data)).convert("RGB")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("1. Input Image")
        st.image(input_image_pil, caption="Uploaded Image", use_column_width=True)

    # Check if models loaded correctly
    if seg_model is not None and seg_processor is not None and pix2pix_generator is not None:
        # Button to trigger processing
        if st.button("Generate Scene"):
            index_map_tensor = None # Initialize
            with st.spinner("Running Segmentation..."):
                # --- Run Segmentation ---
                try:
                    with torch.no_grad():
                        inputs = seg_processor(images=input_image_pil, return_tensors="pt").to(DEVICE)
                        outputs = seg_model(**inputs)
                        predicted_index_map = seg_processor.post_process_semantic_segmentation(
                            outputs, target_sizes=[input_image_pil.size[::-1]] # Use original size
                        )[0].cpu() # Index map [H, W] tensor on CPU
                    index_map_tensor = predicted_index_map # Store for next step

                    # Visualize the segmentation map
                    with col2:
                        st.subheader("2. Segmentation Map")
                        segmented_map_vis = index_map_to_rgb(index_map_tensor, vis_palette)
                        # Resize for consistent display if needed, or show at original resolution
                        # segmented_map_vis_resized = segmented_map_vis.resize(input_image_pil.size, Image.NEAREST)
                        st.image(segmented_map_vis, caption="Mask2Former Output (Cityscapes Classes)", use_column_width=True)

                except Exception as e:
                    st.error(f"Error during segmentation: {e}")
                    st.error("Model might perform poorly on non-photorealistic images.")
                    import traceback
                    traceback.print_exc() # Print detailed error in console

            # Proceed only if segmentation worked
            if index_map_tensor is not None:
                with st.spinner("Generating Realistic Image..."):
                     # --- Prepare Map for GAN ---
                    # 1. Convert index map tensor back to PIL color map using the palette
                    color_map_pil = index_map_to_rgb(index_map_tensor, vis_palette)

                    # 2. Preprocess the PIL color map for the Pix2Pix GAN
                    gan_input_tensor = preprocess_gan_input(color_map_pil).unsqueeze(0).to(DEVICE) # Add batch dim

                    # --- Run GAN Generator ---
                    try:
                        with torch.no_grad():
                            generated_output_tensor = pix2pix_generator(gan_input_tensor).squeeze(0) # Remove batch dim

                        # Postprocess GAN output for display
                        final_image_pil = postprocess_gan_output(generated_output_tensor)

                        # Display final image
                        with col3:
                             st.subheader("3. Generated Image")
                             st.image(final_image_pil, caption="Pix2Pix Output", use_column_width=True)

                    except Exception as e:
                         st.error(f"Error during GAN generation: {e}")
                         import traceback
                         traceback.print_exc()
    else:
         st.error("One or both models failed to load. Cannot proceed. Check console/logs.")

else:
    st.info("Upload an image to begin.")