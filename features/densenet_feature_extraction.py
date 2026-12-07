"""Extract DenseNet121 microstructural descriptors for the property predictors.

For every process condition in the performance CSV, this script:
  1. crops each 1024x1024 experimental micrograph into 512x512 patches and
     extracts the 3072-d descriptor (weight 1.0), and
  2. extracts the same descriptor from the DDPM-generated 512x512 images
     (weight 0.5).

The per-sample descriptors are saved to ``FEATURE_DIR`` as ``X_features.npy``,
``Y_labels.npy`` and ``X_processes.npy``. The real/generated weighting is
applied later, in the regression scripts, during fusion.

Run from the repository root:

    python features/densenet_feature_extraction.py
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import config
from common.densenet import IMAGENET_MEAN, IMAGENET_STD, densenet_descriptors, load_densenet_extractor

REAL_IMG_DIR = config.REAL_IMG_DIR
GEN_IMG_DIR = config.GEN_IMG_DIR
CSV_PATH = config.PERFORMANCE_CSV_PATH
WEIGHTS_PATH = config.DENSENET_WEIGHTS_PATH
OUTPUT_DIR = config.FEATURE_DIR

# DenseNet expects 3-channel input; convert grayscale to 3 channels and apply
# ImageNet normalization.
transform_img = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def process_large_real_image(img_path, stride=512, crop_size=512):
    """Crop a large experimental image into patches and stack them as a batch."""
    img = Image.open(img_path).convert("L")
    w, h = img.size
    patches = []
    for y in range(0, h - crop_size + 1, stride):
        for x in range(0, w - crop_size + 1, stride):
            patch = img.crop((x, y, x + crop_size, y + crop_size))
            patches.append(transform_img(patch))
    return torch.stack(patches)


def process_small_gen_images(img_paths):
    """Load and transform a list of generated 512x512 images."""
    return torch.stack([transform_img(Image.open(p).convert("L")) for p in img_paths])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Pre-trained weights not found: {WEIGHTS_PATH}. "
            "Download densenet121-a639ec97.pth and update config.DENSENET_WEIGHTS_PATH."
        )

    print("Loading pre-trained DenseNet121 ...")
    extractor = load_densenet_extractor(WEIGHTS_PATH, device)

    df = pd.read_csv(CSV_PATH)
    X_features, Y_labels, X_processes = [], [], []

    print("Extracting DenseNet121 multi-scale texture descriptors ...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        filename = row.iloc[0]
        process = row.iloc[1:5].values.astype(np.float32)
        performance = row.iloc[5:7].values.astype(np.float32)

        # A. Experimental (real) large image, weight 1.0.
        real_img_path = os.path.join(REAL_IMG_DIR, filename)
        if os.path.exists(real_img_path):
            real_tensors = process_large_real_image(real_img_path, stride=512).to(device)
            X_features.append(densenet_descriptors(extractor, real_tensors))
            Y_labels.append(performance)
            X_processes.append(process)

        # B. DDPM-generated images for the same condition, weight 0.5.
        cond_str = "_".join(str(int(v)) for v in process)
        gen_paths = [os.path.join(GEN_IMG_DIR, f"{cond_str}_sample{i}.png") for i in range(10)]
        valid_gen_paths = [p for p in gen_paths if os.path.exists(p)]
        if len(valid_gen_paths) > 0:
            gen_tensors = process_small_gen_images(valid_gen_paths).to(device)
            X_features.append(densenet_descriptors(extractor, gen_tensors))
            Y_labels.append(performance)
            X_processes.append(process)

    X = np.array(X_features)
    y = np.array(Y_labels)
    P = np.array(X_processes)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(os.path.join(OUTPUT_DIR, "X_features.npy"), X)
    np.save(os.path.join(OUTPUT_DIR, "Y_labels.npy"), y)
    np.save(os.path.join(OUTPUT_DIR, "X_processes.npy"), P)

    print("Feature extraction complete.")
    print(f"  image features: {X.shape} (expected descriptor dim = {config.DESCRIPTOR_DIM})")
    print(f"  process matrix: {P.shape}")
    print(f"  labels:         {y.shape}")


if __name__ == "__main__":
    main()
