"""Phase-width / thickness extraction for Fig. 5(b, c).

Reads ilastik segmentation masks (HDF5) for one process condition and computes:

  * alpha-phase lath width  : 2 x Euclidean distance transform evaluated on the
                              alpha-phase skeleton.
  * beta-phase thickness    : 2 x medial-axis distance of the beta phase.

Outputs the alpha-width and beta-thickness KDE distributions (real vs. DDPM).

Run from the repository root:

    python microstructure_analysis/width_extraction.py
"""
import glob
import os

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import ListedColormap
from scipy import ndimage
from scipy.stats import gaussian_kde
from skimage.measure import label as sk_label
from skimage.measure import regionprops
from skimage.morphology import (
    binary_closing,
    disk,
    medial_axis,
    remove_small_holes,
    remove_small_objects,
    skeletonize,
)

# ---------------------------------------------------------------------------
# Paths (EDIT THESE)
# ---------------------------------------------------------------------------
DATA_ROOT = r"C:\path\to\article_hdf5\950_1_730_5"
REAL_FOLDER_PATH = os.path.join(DATA_ROOT, "real_images")
DDPM_FOLDER_PATH = os.path.join(DATA_ROOT, "generated_images")
OUTPUT_VIS_DIR = os.path.join(DATA_ROOT, "comparisons_fused")
os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)

ALPHA_LABEL = 1
BETA_LABEL = 2

# Journal-style colors: blue (real / alpha) + orange (DDPM / beta).
COLOR_BLUE = "#8ebcdb"
COLOR_ORANGE = "#fe9f69"
COLOR_DARK = "#333333"
CUSTOM_CMAP = ListedColormap(["#1a1a1a", COLOR_BLUE, COLOR_ORANGE])

# Morphology parameters (all units are pixels, matching the paper).
SCALE_NM_PER_PX = 1.0
ALPHA_CLOSING_RADIUS = 2
MIN_AREA_ALPHA = 45
BETA_MIN_AREA = 50
BETA_MIN_SKEL_LENGTH = 30

sns.set_theme(style="ticks", context="paper", font_scale=1.4)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = COLOR_DARK
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.unicode_minus"] = False


def get_kde_peak(data, bw_adjust=2.5):
    """Location of the KDE peak, matched to Seaborn's ``bw_adjust`` smoothing."""
    if len(data) < 2:
        return np.mean(data) if len(data) > 0 else 0
    if np.var(data) == 0:
        return data[0]

    def custom_bw(kde_obj):
        return kde_obj.scotts_factor() * bw_adjust

    kde = gaussian_kde(data, bw_method=custom_bw)
    x_range = np.linspace(min(data), max(data), 1000)
    return x_range[np.argmax(kde(x_range))]


def filter_beta_islands(beta_binary, min_area=50, min_skel_length=30):
    """Drop beta islands that are too small in area or skeleton length."""
    labeled = sk_label(beta_binary)
    beta_filtered = np.zeros_like(beta_binary)
    for region in regionprops(labeled):
        region_mask = labeled == region.label
        skel = skeletonize(region_mask)
        skel_length = np.sum(skel)
        if region.area >= min_area or skel_length >= min_skel_length:
            beta_filtered[region_mask] = True
    return beta_filtered


def process_single_h5(file_path, filename, vis_dir=None):
    """Extract phase fractions and width/thickness values from one HDF5 mask."""
    with h5py.File(file_path, "r") as f:
        dataset_name = list(f.keys())[0]
        data = f[dataset_name][:]

    mask = np.squeeze(data)
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    alpha_binary_raw = (mask == ALPHA_LABEL).astype(bool)
    beta_binary_raw = (mask == BETA_LABEL).astype(bool)

    # Alpha phase: closing + small-object/hole removal.
    alpha_binary = binary_closing(alpha_binary_raw, disk(ALPHA_CLOSING_RADIUS))
    alpha_binary = remove_small_objects(alpha_binary, min_size=MIN_AREA_ALPHA)
    alpha_binary = remove_small_holes(alpha_binary, area_threshold=MIN_AREA_ALPHA)

    # Beta phase: keep only connected islands of sufficient size / length.
    beta_binary = filter_beta_islands(beta_binary_raw,
                                      min_area=BETA_MIN_AREA,
                                      min_skel_length=BETA_MIN_SKEL_LENGTH)

    total_pixels = mask.size
    alpha_vol_frac = np.sum(alpha_binary_raw) / total_pixels
    beta_vol_frac = np.sum(beta_binary_raw) / total_pixels

    # Alpha-phase width from the skeleton of the distance transform.
    alpha_distance = ndimage.distance_transform_edt(alpha_binary)
    alpha_skeleton = skeletonize(alpha_binary)
    alpha_width_values = alpha_distance[alpha_skeleton] * 2 * SCALE_NM_PER_PX
    img_widths = alpha_width_values[alpha_width_values >= 1.0 * SCALE_NM_PER_PX].tolist()

    # Beta-phase thickness from the medial axis.
    beta_skeleton, beta_distance = medial_axis(beta_binary, return_distance=True)
    beta_thickness_values = beta_distance[beta_skeleton] * 2 * SCALE_NM_PER_PX
    min_beta_width = 0.5 * SCALE_NM_PER_PX
    img_beta_thicknesses = beta_thickness_values[beta_thickness_values >= min_beta_width].tolist()

    if vis_dir:
        fig = plt.figure(figsize=(16, 5.5), dpi=120)

        # (a) cleaned mask.
        plt.subplot(1, 3, 1)
        cleaned_mask = np.zeros_like(mask)
        cleaned_mask[alpha_binary] = ALPHA_LABEL
        cleaned_mask[beta_binary] = BETA_LABEL
        cleaned_mask[cleaned_mask == 0] = ALPHA_LABEL  # background shown as alpha for display
        plt.imshow(cleaned_mask, cmap=CUSTOM_CMAP, vmin=0, vmax=2)
        plt.title(f"(a) Cleaned Mask\n(Alpha Frac: {alpha_vol_frac * 100:.1f}%, "
                  f"Beta Frac: {beta_vol_frac * 100:.1f}%)",
                  fontweight="bold", fontsize=13, pad=10)
        plt.axis("off")

        # (b) alpha width extraction.
        plt.subplot(1, 3, 2)
        plt.imshow(alpha_distance, cmap="gray")
        alpha_y, alpha_x = np.where(alpha_skeleton)
        plt.scatter(alpha_x, alpha_y, c=COLOR_DARK, s=0.5, alpha=0.35)
        plt.title("Alpha Phase Width Extraction\n(Bg: Distance Map, Gray: Skeleton)",
                  fontweight="bold", fontsize=13, pad=10)
        plt.axis("off")

        # (c) beta thickness extraction.
        plt.subplot(1, 3, 3)
        plt.imshow(beta_distance, cmap="gray")
        beta_y, beta_x = np.where(beta_skeleton)
        plt.scatter(beta_x, beta_y, c=COLOR_DARK, s=0.5, alpha=0.35)
        plt.title("Beta Phase Thickness Extraction\n(Bg: Distance Map, Gray: Medial Axis)",
                  fontweight="bold", fontsize=13, pad=10)
        plt.axis("off")

        plt.tight_layout()
        save_path = os.path.join(vis_dir, filename.replace(".h5", "_viz.png"))
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

    return alpha_vol_frac, beta_vol_frac, img_widths, img_beta_thicknesses


def process_dataset(folder_path, label, save_single_vis=False):
    """Process every HDF5 mask in a folder and aggregate the width values."""
    print(f"\nProcessing dataset ({label}): {folder_path}")
    h5_files = glob.glob(os.path.join(folder_path, "*.h5"))
    print(f"Found {len(h5_files)} .h5 files.")

    global_widths = []
    global_beta_thicknesses = []

    vis_dir = os.path.join(folder_path, "visualizations") if save_single_vis else None
    if save_single_vis:
        os.makedirs(vis_dir, exist_ok=True)

    for file_path in h5_files:
        filename = os.path.basename(file_path)
        _, _, w_list, beta_thick_list = process_single_h5(file_path, filename, vis_dir)
        global_widths.extend(w_list)
        global_beta_thicknesses.extend(beta_thick_list)

    peak_w = get_kde_peak(global_widths) if global_widths else 0
    mean_w = np.mean(global_widths) if global_widths else 0
    peak_beta = get_kde_peak(global_beta_thicknesses) if global_beta_thicknesses else 0
    mean_beta = np.mean(global_beta_thicknesses) if global_beta_thicknesses else 0

    print(f"  alpha mean width: {mean_w:.2f} px (peak: {peak_w:.2f} px)")
    print(f"  beta mean thickness: {mean_beta:.2f} px (peak: {peak_beta:.2f} px)")

    return (global_widths, global_beta_thicknesses,
            (mean_w, mean_beta), (peak_w, peak_beta))


def _distribution_plot(real_values, ddpm_values, real_mean, ddpm_mean,
                       xlabel, output_dir, filename, bw_adjust=2.5):
    """Shared KDE distribution plot for one phase metric."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.tick_params(direction="in")
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")

    if len(real_values) > 0:
        sns.kdeplot(real_values, fill=True, color=COLOR_BLUE, edgecolor=COLOR_BLUE,
                    alpha=0.30, linewidth=2.2, ax=ax, bw_adjust=bw_adjust,
                    label=f"Real: {real_mean:.2f} px")
        ax.axvline(real_mean, color=COLOR_BLUE, linestyle="--", linewidth=2.2)
    if len(ddpm_values) > 0:
        sns.kdeplot(ddpm_values, fill=True, color=COLOR_ORANGE, edgecolor=COLOR_ORANGE,
                    alpha=0.30, linewidth=2.2, ax=ax, bw_adjust=bw_adjust,
                    label=f"DDPM: {ddpm_mean:.2f} px")
        ax.axvline(ddpm_mean, color=COLOR_ORANGE, linestyle="--", linewidth=2.2)

    ax.set_xlabel(xlabel, fontsize=22, fontweight="bold", labelpad=10)
    ax.set_ylabel("Probability density", fontsize=22, fontweight="bold", labelpad=10)
    ax.tick_params(axis="both", which="major", labelsize=20)
    ax.legend(fontsize=19, loc="upper right", frameon=False)

    def max_x(v1, v2):
        if not v1 and not v2:
            return 100
        return max(np.percentile(v1, 99.5) if v1 else 0,
                   np.percentile(v2, 99.5) if v2 else 0)

    ax.set_xlim(0, max_x(real_values, ddpm_values) * 1.05)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, bbox_inches="tight", dpi=500)
    plt.close(fig)
    print(f"Distribution plot saved to: {save_path}")
    return save_path


def plot_alpha_width_distribution(real_widths, ddpm_widths, real_means, ddpm_means,
                                  output_dir, bw_adjust=2.5):
    return _distribution_plot(real_widths, ddpm_widths, real_means[0], ddpm_means[0],
                              "alpha phase width (pixels)", output_dir,
                              "alpha_width_distribution.png", bw_adjust)


def plot_beta_thickness_distribution(real_beta, ddpm_beta, real_means, ddpm_means,
                                     output_dir, bw_adjust=2.5):
    return _distribution_plot(real_beta, ddpm_beta, real_means[1], ddpm_means[1],
                              "beta phase thickness (pixels)", output_dir,
                              "beta_thickness_distribution.png", bw_adjust)


def main():
    if not os.path.exists(REAL_FOLDER_PATH) or not os.path.exists(DDPM_FOLDER_PATH):
        print("Error: REAL_FOLDER_PATH or DDPM_FOLDER_PATH does not exist.")
        return

    bw_val = 2.5
    real_widths, real_beta, real_means, _ = process_dataset(REAL_FOLDER_PATH, "Real")
    ddpm_widths, ddpm_beta, ddpm_means, _ = process_dataset(DDPM_FOLDER_PATH, "DDPM")

    print("\nGenerating separate comparison plots ...")
    plot_alpha_width_distribution(real_widths, ddpm_widths, real_means, ddpm_means,
                                  OUTPUT_VIS_DIR, bw_adjust=bw_val)
    plot_beta_thickness_distribution(real_beta, ddpm_beta, real_means, ddpm_means,
                                     OUTPUT_VIS_DIR, bw_adjust=bw_val)

    print("\nBatch merged process finished successfully.")


if __name__ == "__main__":
    main()
