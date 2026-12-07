"""Central configuration for the microstructure-centered ML framework.

This file collects the shared constants and machine-specific paths used across
the pipeline. Before running any script, edit the paths below to point to your
own data, checkpoint and weight files.
"""
import os

import numpy as np

# ---------------------------------------------------------------------------
# Machine-specific root (EDIT THIS)
# ---------------------------------------------------------------------------
# The original cluster layout is shown as an example. Replace DATA_ROOT with
# the parent directory that contains the "DDPM_new" and "DDPM2" folders.
DATA_ROOT = "/home/qinhao/DDPM"  # TODO: change to your own root directory

# --- DDPM training data ----------------------------------------------------
TRAIN_IMG_DIR = os.path.join(DATA_ROOT, "DDPM_new", "images")
TRAIN_CSV_PATH = os.path.join(DATA_ROOT, "DDPM_new", "label.csv")
TEST_IMG_DIR = os.path.join(DATA_ROOT, "DDPM2", "test_images")
TEST_CSV_PATH = os.path.join(DATA_ROOT, "DDPM2", "label_test.csv")
CHECKPOINT_DIR = os.path.join(DATA_ROOT, "DDPM2", "DDPM_para_512")

# --- DenseNet feature extraction ------------------------------------------
REAL_IMG_DIR = os.path.join(DATA_ROOT, "DDPM_new", "ML_DATA", "image", "original_big")
GEN_IMG_DIR = os.path.join(DATA_ROOT, "DDPM2", "ML_DATA", "images", "generated")
PERFORMANCE_CSV_PATH = os.path.join(
    DATA_ROOT, "DDPM_new", "ML_DATA", "label_performance.csv"
)
DENSENET_WEIGHTS_PATH = os.path.join(DATA_ROOT, "DDPM_new", "densenet121-a639ec97.pth")

# --- Extracted features / results / saved models --------------------------
FEATURE_DIR = os.path.join(DATA_ROOT, "DDPM2", "ML_DATA", "image_feature")
RESULT_DIR = os.path.join(DATA_ROOT, "DDPM2", "ML_DATA", "result")
MODEL_DIR = os.path.join(DATA_ROOT, "DDPM2", "ML_DATA", "model")

# --- NSGA-II optimization -------------------------------------------------
DDPM_CHECKPOINT_PATH = os.path.join(
    DATA_ROOT, "DDPM2", "DDPM_para_512", "ddpm_512_epoch_800.pth"
)
INITIAL_POP_CSV = os.path.join(DATA_ROOT, "DDPM2", "initial_para.csv")
NSGA2_OUTPUT_DIR = os.path.join(DATA_ROOT, "DDPM2", "NSGA2_result")

# ---------------------------------------------------------------------------
# Shared physical / model constants
# ---------------------------------------------------------------------------
IMG_SIZE = 512     # micrograph side length in pixels
TIMESTEPS = 1000   # number of diffusion steps
N_PROCESS = 4      # heat-treatment parameters: T1, t1, T2, t2

# Search-space bounds of the process parameters. The DDPM normalizes the
# conditioning vector to [0, 1] using these bounds; NSGA-II also uses them as
# the variable bounds.
PROCESS_MIN = np.array([900.0, 1.0, 670.0, 1.0], dtype=np.float32)
PROCESS_MAX = np.array([1100.0, 5.0, 790.0, 5.0], dtype=np.float32)

# DenseNet121 descriptor: 1024 channels x {global-average, global-max,
# global-min} pooling.
DENSENET_FEATURE_DIM = 1024
DESCRIPTOR_DIM = DENSENET_FEATURE_DIM * 3  # 3072
