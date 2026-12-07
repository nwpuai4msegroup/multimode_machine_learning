"""Virtual lab: DDPM generation -> DenseNet features -> SVR property prediction.

This module bundles the trained DDPM generator, the DenseNet121 feature
extractor, and the two deployed SVR models into a single callable pipeline that
``nsga2_optimizer.py`` evaluates for every candidate heat-treatment schedule.

The models are loaded once at import time. The U-Net and DenseNet definitions
are imported from ``common`` so they cannot drift from the training/extraction
scripts.
"""
import os
import sys

import joblib
import numpy as np
import torch
from torchvision import transforms

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import config
from common.ddpm import ConditionalUNet, make_diffusion_schedule
from common.densenet import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    densenet_descriptors,
    load_densenet_extractor,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = config.DDPM_CHECKPOINT_PATH
ML_MODELS_DIR = config.MODEL_DIR
IMG_SIZE = config.IMG_SIZE
TIMESTEPS = config.TIMESTEPS

# Process-parameter bounds used to normalize the DDPM conditioning vector.
train_min = config.PROCESS_MIN
train_max = config.PROCESS_MAX

# Precomputed diffusion schedule.
betas, alphas, alphas_cumprod, _, _ = make_diffusion_schedule(TIMESTEPS, device)

_normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

print("Initializing the virtual lab ...")

# ---- Load the two deployed SVR pipelines ----
try:
    final_yield_model = joblib.load(os.path.join(ML_MODELS_DIR, "Final_Yield_Strength.pkl"))
    final_elo_model = joblib.load(os.path.join(ML_MODELS_DIR, "Final_Elongation.pkl"))
    print("Loaded SVR prediction pipelines.")
except Exception as e:
    raise RuntimeError(
        f"Failed to load SVR models from {ML_MODELS_DIR}. "
        "Run regression/svr_final_deploy.py first."
    ) from e

# ---- Load the DenseNet121 feature extractor ----
try:
    densenet_extractor = load_densenet_extractor(config.DENSENET_WEIGHTS_PATH, device)
    print("Loaded DenseNet121 feature extractor.")
except Exception as e:
    raise RuntimeError(
        f"Failed to load DenseNet121 weights from {config.DENSENET_WEIGHTS_PATH}."
    ) from e

# ---- Load the DDPM U-Net ----
try:
    unet_model = ConditionalUNet(
        down_channels=(64, 128, 256, 512, 1024),
        up_channels=(1024, 512, 256, 128, 64),
        dropout_rate=0.0,
    ).to(device)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    target_state = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    clean_state_dict = {
        k.replace("module.", "").replace("model.", ""): v for k, v in target_state.items()
    }
    load_result = unet_model.load_state_dict(clean_state_dict, strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        print("Warning: U-Net weight keys mismatch "
              "(some layers may be randomly initialized, predictions unreliable):")
        print(f"  missing: {load_result.missing_keys}")
        print(f"  unexpected: {load_result.unexpected_keys}")
    unet_model.eval()
    print("Loaded DDPM U-Net.")
except Exception as e:
    raise RuntimeError(f"Failed to load U-Net weights from {CHECKPOINT_PATH}.") from e


def get_densenet_features_from_ddpm(img_tensors):
    """Extract the 3072-d descriptor from DDPM image tensors in [-1, 1]."""
    x = (img_tensors + 1.0) / 2.0
    x = torch.clamp(x, 0.0, 1.0)
    x = x.repeat(1, 3, 1, 1)  # DenseNet expects 3 channels
    x = _normalize(x)
    return densenet_descriptors(densenet_extractor, x)


def predict_performance_with_svr(proc_array, img_features_dense):
    """Predict (yield strength, uniform elongation) from process + descriptors."""
    X_full_input = np.concatenate(
        [proc_array.reshape(1, -1), img_features_dense.reshape(1, -1)], axis=1
    )
    pred_y = final_yield_model.predict(X_full_input)[0]
    pred_e = final_elo_model.predict(X_full_input)[0]
    return float(pred_y), float(pred_e)
