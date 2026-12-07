"""Train and save the final full-dataset SVR deployment models.

This script trains the two deployment models used by the NSGA-II virtual lab:

  * Yield strength: PCA (5 components) on the 3072-d descriptors + process
    parameters, with the LOO-consensus SVR hyperparameters.
  * Uniform elongation: the four stability-selected descriptors (indices 46,
    843, 322, 319) + process parameters, with the LOO-consensus SVR
    hyperparameters.

It saves the PCA scree plot, the parity plots, and ``.pkl`` files containing the
full scikit-learn pipelines to ``MODEL_DIR``.

Run from the repository root:

    python regression/svr_final_deploy.py
"""
import os
import sys

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import config

DATA_DIR = config.FEATURE_DIR
MODEL_DIR = config.MODEL_DIR
os.makedirs(MODEL_DIR, exist_ok=True)

REAL_WEIGHT = 1.0
GEN_WEIGHT = 0.5
PCA_N = 5  # PCA dimension for the yield-strength model

# Uniform-elongation: the four stability-selected descriptor indices (Fig. 6e).
FIXED_ELO_FEATURES = [843, 46, 319, 322]

# LOO-consensus SVR hyperparameters (from regression/svr_nested_loo.py).
YIELD_C, YIELD_GAMMA, YIELD_EPSILON = 1.0, "scale", 0.05
ELO_C, ELO_GAMMA, ELO_EPSILON = 0.7, "scale", 0.1

# Journal-style colors.
COLOR_MAIN = "#8ebcdb"
COLOR_EDGE = "#2c3e50"

matplotlib.rcParams["font.family"] = "Arial"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["axes.unicode_minus"] = False
sns.set(style="ticks", rc={"font.family": "Arial"})


def load_and_fuse_data():
    """Load extracted features and fuse the real/generated rows per condition."""
    X_img_raw = np.load(os.path.join(DATA_DIR, "X_features.npy"))
    y_raw = np.load(os.path.join(DATA_DIR, "Y_labels.npy"))
    X_proc_raw = np.load(os.path.join(DATA_DIR, "X_processes.npy"))

    X_img_fused, y_fused, X_proc_fused = [], [], []
    for proc in np.unique(X_proc_raw, axis=0):
        idx = np.where((X_proc_raw == proc).all(axis=1))[0]
        if len(idx) == 2:
            merged = (X_img_raw[idx[0]] * REAL_WEIGHT + X_img_raw[idx[1]] * GEN_WEIGHT) / (
                REAL_WEIGHT + GEN_WEIGHT
            )
            X_img_fused.append(merged)
            y_fused.append(y_raw[idx[0]])
            X_proc_fused.append(proc)
        elif len(idx) == 1:
            X_img_fused.append(X_img_raw[idx[0]])
            y_fused.append(y_raw[idx[0]])
            X_proc_fused.append(proc)
    return np.array(X_img_fused), np.array(X_proc_fused), np.array(y_fused)


def plot_pca_variance(model, save_path):
    """Bar + cumulative step plot of the PCA explained-variance ratio."""
    pca_obj = model.regressor_.named_steps["prep"].named_transformers_["img_pca"].named_steps["pca"]
    exp_var = pca_obj.explained_variance_ratio_
    cum_var = np.cumsum(exp_var)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=500)
    x_steps = range(1, len(exp_var) + 1)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.bar(x_steps, exp_var, alpha=0.6, align="center", label="Individual variance",
           color=COLOR_MAIN, edgecolor="white", linewidth=0.5, zorder=2)
    ax.step(x_steps, cum_var, where="mid", label="Cumulative variance",
            color=COLOR_EDGE, lw=2.0, zorder=3)

    last_x = list(x_steps)[-1]
    last_cum = cum_var[-1]
    xlim_left, _ = ax.get_xlim()
    ax.plot([last_x, xlim_left], [last_cum, last_cum], "--", color="#808080",
            lw=1.5, alpha=0.8, zorder=5)
    ax.text(last_x, last_cum + 0.03, f"{last_cum:.1%}", ha="center", va="bottom",
            fontsize=16, fontweight="bold", color="#808080")

    ax.set_xlabel("Principal component index", fontsize=18, fontweight="bold", labelpad=10)
    ax.set_ylabel("Explained variance ratio", fontsize=18, fontweight="bold", labelpad=10)
    ax.set_xticks(list(x_steps))
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", which="major", direction="in", bottom=True, top=False,
                   length=6, width=1.2, labelsize=16)
    ax.tick_params(axis="y", which="major", direction="in", left=True, right=False,
                   length=6, width=1.2, labelsize=16)
    ax.minorticks_off()
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")

    leg = ax.legend(prop={"size": 14, "weight": "bold"}, loc="upper left",
                    frameon=True, facecolor="white", edgecolor="none")
    plt.setp(leg.get_texts(), fontweight="bold")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=500)
    plt.close(fig)
    print(f"PCA scree plot saved to: {save_path}")


def _parity_plot(y_true, y_pred, xlabel, ylabel, title, r2, mae, filename):
    """Shared parity-plot routine for the two deployment models."""
    fig, ax = plt.subplots(figsize=(7, 6), dpi=600)
    label_str = f"Data points\n$R^2$ = {r2:.3f}\nMAE = {mae:.2f}"
    ax.scatter(y_true, y_pred, c=COLOR_MAIN, s=120, alpha=0.85, marker="o",
               edgecolors=COLOR_EDGE, linewidth=1.2, zorder=3, label=label_str)

    all_vals = np.concatenate([y_true, y_pred])
    vmin, vmax = all_vals.min() * 0.95, all_vals.max() * 1.05
    ax.plot([vmin, vmax], [vmin, vmax], "k--", lw=1.5, alpha=0.6, zorder=1)
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)

    ax.set_title(title, fontsize=18, fontweight="bold", pad=12, color="black")
    ax.set_xlabel(xlabel, fontsize=18, fontweight="bold", labelpad=10, color="black")
    ax.set_ylabel(ylabel, fontsize=18, fontweight="bold", labelpad=10, color="black")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color("black")
    ax.tick_params(axis="x", which="major", direction="in", bottom=True, top=False,
                   length=6, width=1.2, labelsize=12, colors="black")
    ax.tick_params(axis="y", which="major", direction="in", left=True, right=False,
                   length=6, width=1.2, labelsize=12, colors="black")
    ax.minorticks_off()
    ax.legend(fontsize=12, loc="upper left", frameon=False)
    ax.set_aspect("equal")

    plt.tight_layout()
    save_path = os.path.join(MODEL_DIR, f"{filename}.png")
    plt.savefig(save_path, bbox_inches="tight", dpi=600, facecolor="white")
    plt.close(fig)
    return save_path


def plot_and_save_yield(model, y_true, X, filename="Final_Yield_Strength"):
    y_pred = model.predict(X)
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    save_path = _parity_plot(
        y_true, y_pred, "Experimental true values (MPa)", "Predicted values (MPa)",
        "Full dataset SVR Yield Strength", r2, mae, filename,
    )
    joblib.dump(model, os.path.join(MODEL_DIR, f"{filename}.pkl"))
    print(f"Yield-strength parity plot and model saved: {save_path}")


def plot_and_save_elongation(model, y_true, X, filename="Final_Elongation"):
    y_pred = model.predict(X)
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    save_path = _parity_plot(
        y_true, y_pred, "Experimental true values (%)", "Predicted values (%)",
        "Full dataset SVR Uniform Elongation", r2, mae, filename,
    )
    joblib.dump(model, os.path.join(MODEL_DIR, f"{filename}.pkl"))
    print(f"Elongation parity plot and model saved: {save_path}")


def main():
    print("Loading and fusing full dataset ...")
    X_img, X_proc, Y = load_and_fuse_data()
    proc_dim = X_proc.shape[1]
    X_full_input = np.hstack([X_proc, X_img])

    idx_proc = list(range(proc_dim))
    idx_img_all = list(range(proc_dim, proc_dim + X_img.shape[1]))
    idx_img_elo = [proc_dim + i for i in FIXED_ELO_FEATURES]

    # ---- Yield strength (PCA 5 + consensus SVR) ----
    print("Training yield-strength deployment model (LOO-consensus params) ...")
    y_yield = Y[:, 0]

    yield_img_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=PCA_N, svd_solver="full")),
    ])
    yield_preprocessor = ColumnTransformer([
        ("proc_scale", StandardScaler(), idx_proc),
        ("img_pca", yield_img_pipe, idx_img_all),
    ])
    yield_svr_pipe = Pipeline([
        ("prep", yield_preprocessor),
        ("svr", SVR(kernel="rbf", C=YIELD_C, gamma=YIELD_GAMMA, epsilon=YIELD_EPSILON)),
    ])
    final_yield_model = TransformedTargetRegressor(
        regressor=yield_svr_pipe, transformer=StandardScaler()
    )
    final_yield_model.fit(X_full_input, y_yield)
    print(f"Yield model trained (C={YIELD_C}, gamma={YIELD_GAMMA}, epsilon={YIELD_EPSILON}).")

    plot_pca_variance(final_yield_model, os.path.join(MODEL_DIR, "PCA_Scree_Plot.png"))

    # ---- Uniform elongation (4 fixed features + consensus SVR) ----
    print("Training elongation deployment model (LOO-consensus params) ...")
    y_elo = Y[:, 1]

    elo_preprocessor = ColumnTransformer([
        ("proc_scale", StandardScaler(), idx_proc),
        ("img_fixed", StandardScaler(), idx_img_elo),
    ])
    elo_svr_pipe = Pipeline([
        ("prep", elo_preprocessor),
        ("svr", SVR(kernel="rbf", C=ELO_C, gamma=ELO_GAMMA, epsilon=ELO_EPSILON)),
    ])
    final_elo_model = TransformedTargetRegressor(
        regressor=elo_svr_pipe, transformer=StandardScaler()
    )
    final_elo_model.fit(X_full_input, y_elo)
    print(f"Elongation model trained (C={ELO_C}, gamma={ELO_GAMMA}, epsilon={ELO_EPSILON}).")

    plot_and_save_yield(final_yield_model, y_yield, X_full_input)
    plot_and_save_elongation(final_elo_model, y_elo, X_full_input)

    print("\nDeployment pipeline complete.")
    print(f"Files in model directory: {os.listdir(MODEL_DIR)}")


if __name__ == "__main__":
    main()
