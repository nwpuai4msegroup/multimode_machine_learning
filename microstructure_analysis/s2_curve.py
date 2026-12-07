"""Two-point correlation function S2(r) for Fig. 5(d).

Computes the FFT-accelerated two-point correlation function of the segmented
alpha phase (without periodic boundary conditions) and compares the real and
DDPM-generated micrographs against the theoretical asymptotic limit phi^2.

Run from the repository root:

    python microstructure_analysis/s2_curve.py
"""
import glob
import os

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

matplotlib.rcParams["font.family"] = "Arial"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stixsans"
sns.set_theme(style="ticks", rc={"font.family": "Arial"})

# ---------------------------------------------------------------------------
# Paths (EDIT THESE)
# ---------------------------------------------------------------------------
DATA_ROOT = r"C:\path\to\article_hdf5\950_1_730_5"
DIR_REAL = os.path.join(DATA_ROOT, "real_images_4picture")
DIR_DDPM = os.path.join(DATA_ROOT, "generated_images")
OUTPUT_DIR = os.path.join(DATA_ROOT, "comparisons_fused", "Comparison_Results_950_1_730_5")
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALPHA_LABEL = 1

COLOR_REAL = "#8ebcdb"
COLOR_DDPM = "#fe9f69"
COLOR_THEO = "#2c3e50"


def compute_2pcf_fft(mask):
    """FFT-based two-point correlation without periodic boundary assumptions."""
    img = (mask == ALPHA_LABEL).astype(float)
    N, M = img.shape

    f = np.fft.fft2(img, s=(2 * N, 2 * M))
    s2_unnorm = np.fft.ifft2(f * np.conj(f)).real

    window = np.ones_like(img)
    f_w = np.fft.fft2(window, s=(2 * N, 2 * M))
    overlap = np.fft.ifft2(f_w * np.conj(f_w)).real

    s2 = s2_unnorm / np.maximum(overlap, 1.0)
    s2_shifted = np.fft.fftshift(s2)

    center_y, center_x = N, M
    y, x = np.indices((2 * N, 2 * M))
    r = np.round(np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)).astype(int)

    tbin = np.bincount(r.ravel(), s2_shifted.ravel())
    nr = np.bincount(r.ravel())
    radial_profile = tbin / np.maximum(nr, 1)

    max_r = min(N, M) // 2
    return radial_profile[:max_r]


def process_single_image(file_path):
    with h5py.File(file_path, "r") as f:
        dataset_name = list(f.keys())[0]
        mask = np.squeeze(f[dataset_name][:])
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return compute_2pcf_fft(mask)


def get_folder_average_2pcf(folder_path, label):
    print(f"Computing 2PCF for [{label}] via FFT acceleration ...")
    files = glob.glob(os.path.join(folder_path, "*.h5"))
    if len(files) == 0:
        raise FileNotFoundError(f"No .h5 files found in: {folder_path}")

    all_2pcf = []
    for idx, f in enumerate(files):
        if idx > 0 and idx % 20 == 0:
            print(f"  processed {idx}/{len(files)} ...")
        all_2pcf.append(process_single_image(f))

    avg_2pcf = np.mean(all_2pcf, axis=0)
    print(f"[{label}] processed {len(files)} images successfully.")
    return avg_2pcf


def main():
    print("=== Starting microstructural 2PCF evaluation ===")
    real_2pcf = get_folder_average_2pcf(DIR_REAL, "Real")
    ddpm_2pcf = get_folder_average_2pcf(DIR_DDPM, "DDPM")

    r_real = np.arange(len(real_2pcf))
    r_ddpm = np.arange(len(ddpm_2pcf))

    fig, ax = plt.subplots(figsize=(7, 6), dpi=500, constrained_layout=True)

    ax.plot(r_real, real_2pcf, label="Real images", color=COLOR_REAL,
            linewidth=4, zorder=3)
    ax.plot(r_ddpm, ddpm_2pcf, label="DDPM generated", color=COLOR_DDPM,
            linewidth=4, dashes=(0.1, 2.5), dash_capstyle="round",
            dash_joinstyle="round", zorder=4)

    vol_frac_real = real_2pcf[0]
    vol_frac_ddpm = ddpm_2pcf[0]
    ax.axhline(vol_frac_real ** 2, color=COLOR_THEO, linestyle=":", linewidth=1.5,
               label=r"Theoretical asymptotic limit $\phi^2$")

    ax.set_xlabel(r"Spatial distance $\mathbf{r}$ (pixels)",
                  fontsize=22, fontweight="bold", labelpad=10, fontname="Arial")
    ax.set_ylabel(r"Correlation probability $\mathbf{S_2(r)}$",
                  fontsize=22, fontweight="bold", labelpad=10, fontname="Arial")
    ax.set_xlim(0, 150)

    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")
    ax.tick_params(axis="both", which="major", direction="in", length=6, width=1.5,
                   labelsize=20)
    ax.minorticks_off()
    ax.legend(fontsize=20, loc="upper right", frameon=False)

    save_path = os.path.join(OUTPUT_DIR, "2PCF_Comparison_950_1_730_5.png")
    plt.savefig(save_path, bbox_inches="tight", dpi=400)
    plt.close(fig)
    print(f"Evaluation complete. Plot saved to: {save_path}")


if __name__ == "__main__":
    main()
