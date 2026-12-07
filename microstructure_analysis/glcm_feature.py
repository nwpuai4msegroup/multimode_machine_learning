"""Texture metrics for Fig. 5(e-h): GLCM contrast/homogeneity, local variance,
and characteristic length.

For every process condition (real vs. generated image folders), this script
computes four grayscale texture statistics and produces one parity plot per
metric (real vs. generated, with training/test points distinguished).

Run from the repository root:

    python microstructure_analysis/glcm_feature.py
"""
import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.fft import fft2, fftshift, ifft2
from skimage.feature import graycomatrix, graycoprops

matplotlib.rcParams["font.family"] = "Arial"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["axes.edgecolor"] = "black"

COLORS = {"blue": "#8ebcdb", "orange": "#fe9f69", "dark": "#2c3e50"}

# ---------------------------------------------------------------------------
# Paths (EDIT THESE)
# ---------------------------------------------------------------------------
# All 25 process conditions live under a single root; each condition is a
# subfolder with ``real_images/`` and ``generated_images/``.
ROOT_DIR = r"C:\path\to\images"

# Test-set process conditions (the same three unseen conditions as in the paper).
TEST_SET = {"900_4_790_2", "1000_3_730_3", "1100_3_760_1"}

GLCM_DISTANCES = [1, 2, 3, 5, 7]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
VAR_KERNEL = 5
S2_MAX_R = 200


def compute_local_variance(img_gray, kernel_size=5):
    """Mean local grayscale variance over a ``kernel_size`` x ``kernel_size`` window."""
    img = img_gray.astype(np.float64)
    mu = cv2.blur(img, (kernel_size, kernel_size))
    mu2 = cv2.blur(img ** 2, (kernel_size, kernel_size))
    var_map = np.clip(mu2 - mu ** 2, 0, None)
    return var_map.mean()


def compute_S2_grayscale(img_gray, max_r=200):
    """Characteristic length Lc from the normalized grayscale autocorrelation."""
    img = img_gray.astype(np.float64)
    mu = img.mean()
    sigma = img.std()
    if sigma < 1e-6:
        return 0.0

    J = img - mu
    F = fft2(J)
    autocorr = fftshift(ifft2(F * np.conj(F)).real) / J.size
    s2_full = autocorr / (sigma ** 2)

    h, w = s2_full.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.int32)

    radial_sum = np.bincount(R.ravel(), s2_full.ravel())
    radial_count = np.bincount(R.ravel())
    radial_mean = radial_sum / radial_count

    r = np.arange(len(radial_mean))
    mask = r <= max_r
    r, s2 = r[mask], radial_mean[mask]

    def find_crossing(r_arr, s_arr, target):
        below = np.where(s_arr < target)[0]
        if len(below) == 0:
            return r_arr[-1]
        idx = below[0]
        if idx == 0:
            return r_arr[0]
        return r_arr[idx - 1] + (target - s_arr[idx - 1]) * (r_arr[idx] - r_arr[idx - 1]) / (
            s_arr[idx] - s_arr[idx - 1]
        )

    return find_crossing(r, s2, 1.0 / np.e)


def compute_glcm_features(img_gray, distances, angles):
    """Mean GLCM contrast and homogeneity over the given distances and angles."""
    glcm = graycomatrix(img_gray, distances=distances, angles=angles,
                        levels=256, symmetric=True, normed=True)
    contrast = np.mean(graycoprops(glcm, "contrast"))
    homogeneity = np.mean(graycoprops(glcm, "homogeneity"))
    return contrast, homogeneity


def process_condition_folder(condition_dir, glcm_distances, glcm_angles, var_k=5, max_r=200):
    """Compute the four metrics for one condition's real/generated image folders."""
    real_dir = os.path.join(condition_dir, "real_images")
    gen_dir = os.path.join(condition_dir, "generated_images")
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    real_files = [os.path.join(real_dir, f) for f in os.listdir(real_dir)
                  if os.path.splitext(f)[1].lower() in valid_exts] if os.path.exists(real_dir) else []
    gen_files = [os.path.join(gen_dir, f) for f in os.listdir(gen_dir)
                 if os.path.splitext(f)[1].lower() in valid_exts] if os.path.exists(gen_dir) else []

    if not real_files or not gen_files:
        return None

    def _metric_lists(files):
        contrast, homo, var, lc = [], [], [], []
        for f in files:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            c, h = compute_glcm_features(img, glcm_distances, glcm_angles)
            contrast.append(c)
            homo.append(h)
            var.append(compute_local_variance(img, var_k))
            lc.append(compute_S2_grayscale(img, max_r))
        return contrast, homo, var, lc

    real_contrast, real_homo, real_var, real_lc = _metric_lists(real_files)
    gen_contrast, gen_homo, gen_var, gen_lc = _metric_lists(gen_files)

    if not real_contrast or not gen_contrast:
        return None

    def stats(arr):
        arr = np.asarray(arr)
        return arr.mean(), arr.std()

    return {
        "n_real": len(real_contrast),
        "n_gen": len(gen_contrast),
        "real_contrast_mean": stats(real_contrast)[0],
        "real_contrast_std": stats(real_contrast)[1],
        "gen_contrast_mean": stats(gen_contrast)[0],
        "gen_contrast_std": stats(gen_contrast)[1],
        "real_homogeneity_mean": stats(real_homo)[0],
        "real_homogeneity_std": stats(real_homo)[1],
        "gen_homogeneity_mean": stats(gen_homo)[0],
        "gen_homogeneity_std": stats(gen_homo)[1],
        "real_local_var_mean": stats(real_var)[0],
        "real_local_var_std": stats(real_var)[1],
        "gen_local_var_mean": stats(gen_var)[0],
        "gen_local_var_std": stats(gen_var)[1],
        "real_Lc_mean": stats(real_lc)[0],
        "real_Lc_std": stats(real_lc)[1],
        "gen_Lc_mean": stats(gen_lc)[0],
        "gen_Lc_std": stats(gen_lc)[1],
    }


def batch_process(root_dir, test_conditions=None, glcm_distances=None):
    """Process every condition subfolder under ``root_dir``."""
    if glcm_distances is None:
        glcm_distances = GLCM_DISTANCES
    records = []

    cond_list = sorted(d for d in os.listdir(root_dir)
                       if os.path.isdir(os.path.join(root_dir, d)))
    print(f"[process] root: {root_dir}")
    print(f"[GLCM] distances: {glcm_distances}, angles: 4-direction average")

    for cond_name in cond_list:
        result = process_condition_folder(
            os.path.join(root_dir, cond_name), glcm_distances, GLCM_ANGLES
        )
        if result is None:
            print(f"  [skip] {cond_name}: real or generated images empty")
            continue
        result["condition"] = cond_name
        result["is_test"] = cond_name in test_conditions if test_conditions else False
        records.append(result)
        print(f"  [done] {cond_name} | real={result['n_real']}, gen={result['n_gen']}")

    return pd.DataFrame(records)


def _parity_plot(df, key, label_name, save_path, dpi=400):
    """Parity plot (real vs. generated) for one metric, with error bars."""
    train_df = df[~df["is_test"]].copy()
    test_df = df[df["is_test"]].copy()
    real_col = f"real_{key}_mean"
    gen_col = f"gen_{key}_mean"

    fig, ax = plt.subplots(figsize=(7, 7))

    if len(train_df) > 0:
        ax.scatter(train_df[real_col], train_df[gen_col], c=COLORS["blue"], s=100,
                   alpha=0.85, edgecolors=COLORS["dark"], linewidth=1.2,
                   zorder=3, label="Training set")
        ax.errorbar(train_df[real_col], train_df[gen_col],
                    xerr=train_df[f"real_{key}_std"], yerr=train_df[f"gen_{key}_std"],
                    fmt="none", ecolor=COLORS["blue"], alpha=0.6,
                    capsize=3, capthick=1.2, elinewidth=1.2, zorder=2)
    if len(test_df) > 0:
        ax.scatter(test_df[real_col], test_df[gen_col], c=COLORS["orange"], s=140,
                   alpha=0.9, marker="D", edgecolors=COLORS["dark"], linewidth=1.2,
                   zorder=4, label="Test set")
        ax.errorbar(test_df[real_col], test_df[gen_col],
                    xerr=test_df[f"real_{key}_std"], yerr=test_df[f"gen_{key}_std"],
                    fmt="none", ecolor=COLORS["orange"], alpha=0.7,
                    capsize=3, capthick=1.2, elinewidth=1.2, zorder=2)

    all_vals = np.concatenate([df[real_col].values, df[gen_col].values])
    vmin, vmax = all_vals.min() * 0.95, all_vals.max() * 1.05
    ax.plot([vmin, vmax], [vmin, vmax], "k--", lw=1.5, alpha=0.6, zorder=1, label="$y=x$")

    ax.set_xlabel(f"Real {label_name}", fontsize=22, fontweight="bold", labelpad=8, color="black")
    ax.set_ylabel(f"Generated {label_name}", fontsize=22, fontweight="bold", labelpad=8, color="black")

    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")
    ax.tick_params(axis="both", which="major", direction="in", length=6, width=1.5, labelsize=20)
    ax.minorticks_off()
    ax.legend(fontsize=20, loc="upper left", frameon=False)
    ax.set_aspect("equal")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)

    plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print(f"[saved] {save_path}")


def main():
    df = batch_process(ROOT_DIR, test_conditions=TEST_SET, glcm_distances=GLCM_DISTANCES)
    df.to_csv("four_metrics_parity.csv", index=False)

    print(f"\n[done] processed {len(df)} process conditions")
    print(df[["condition", "real_contrast_mean", "gen_contrast_mean",
              "real_homogeneity_mean", "gen_homogeneity_mean",
              "real_local_var_mean", "gen_local_var_mean",
              "real_Lc_mean", "gen_Lc_mean"]].round(4))

    _parity_plot(df, "contrast", "contrast", "GLCM_Contrast_Parity.png", dpi=400)
    _parity_plot(df, "homogeneity", "homogeneity", "GLCM_Homogeneity_Parity.png", dpi=400)
    _parity_plot(df, "local_var", "local variance", "Local_Variance_Parity.png", dpi=400)
    _parity_plot(df, "Lc", "$L_c$", "Characteristic_Length_Parity.png", dpi=400)


if __name__ == "__main__":
    main()
