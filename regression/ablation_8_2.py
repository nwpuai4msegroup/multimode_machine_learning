"""8:2 train/test split with ablation for the property predictors (Fig. 6).

Reproduces Fig. 6(a-f):

  * Yield strength: process-only baseline vs. PCA-compressed image features
    fused with process parameters.
  * Uniform elongation: process-only baseline vs. the four screened image
    features fused with process parameters.

The 25 samples are split 20 train / 5 test with a fixed random seed. Four parity
plots are saved to ``RESULT_DIR``.

Run from the repository root:

    python regression/ablation_8_2.py
"""
import os
import sys
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import config

DATA_DIR = config.FEATURE_DIR
RESULT_DIR = config.RESULT_DIR
os.makedirs(RESULT_DIR, exist_ok=True)

REAL_WEIGHT = 1.0
GEN_WEIGHT = 0.5
PCA_COMPONENTS = 5
FIXED_IMG = [843, 46, 319, 322]  # stability-selected elongation descriptors
SEED = 20

matplotlib.rcParams["font.family"] = "Arial"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["axes.unicode_minus"] = False


def load_and_fuse_data():
    """Load extracted features and fuse the real/generated rows per condition."""
    Xir = np.load(os.path.join(DATA_DIR, "X_features.npy"))
    yr = np.load(os.path.join(DATA_DIR, "Y_labels.npy"))
    Xpr = np.load(os.path.join(DATA_DIR, "X_processes.npy"))
    Xif, yf, Xpf = [], [], []
    for p in np.unique(Xpr, axis=0):
        idx = np.where((Xpr == p).all(1))[0]
        if len(idx) == 2:
            merged = (Xir[idx[0]] * REAL_WEIGHT + Xir[idx[1]] * GEN_WEIGHT) / (
                REAL_WEIGHT + GEN_WEIGHT
            )
            Xif.append(merged)
            yf.append(yr[idx[0]])
            Xpf.append(p)
        elif len(idx) == 1:
            Xif.append(Xir[idx[0]])
            yf.append(yr[idx[0]])
            Xpf.append(p)
    return np.array(Xif), np.array(Xpf), np.array(yf)


def plot_parity(ytr, yptr, yte, ypte, r2tr, r2te, xlabel, ylabel, filename):
    fig, ax = plt.subplots(figsize=(7, 6), dpi=600)
    ax.scatter(ytr, yptr, c="#8ebcdb", s=120, alpha=0.85, marker="o",
               edgecolors="#2c3e50", lw=1.2, zorder=3,
               label=f"Training set ($R^2$={r2tr:.3f})")
    ax.scatter(yte, ypte, c="#fe9f69", s=140, alpha=0.9, marker="D",
               edgecolors="#2c3e50", lw=1.2, zorder=4,
               label=f"Test set ($R^2$={r2te:.3f})")

    v = np.concatenate([ytr, yte, yptr, ypte])
    lo, hi = v.min() * 0.95, v.max() * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, alpha=0.6, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)

    ax.set_xlabel(xlabel, fontsize=22, fontweight="bold", labelpad=10, color="black")
    ax.set_ylabel(ylabel, fontsize=22, fontweight="bold", labelpad=10, color="black")
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")
    ax.tick_params(axis="x", direction="in", length=6, width=1.2, labelsize=20)
    ax.tick_params(axis="y", direction="in", length=6, width=1.2, labelsize=20)
    ax.minorticks_off()
    ax.legend(fontsize=20, loc="upper left", frameon=False)
    ax.set_aspect("equal")

    plt.tight_layout()
    save_path = os.path.join(RESULT_DIR, filename)
    plt.savefig(save_path, bbox_inches="tight", dpi=600, facecolor="white")
    plt.close(fig)
    print(f"saved: {save_path}")


def main():
    print("Loading data ...")
    Xi, Xp, y = load_and_fuse_data()
    print(f"Fused: {len(Xi)} samples (proc={Xp.shape[1]}, img={Xi.shape[1]})")

    proc_dim = Xp.shape[1]
    Xf = np.hstack([Xp, Xi])
    idx_proc = list(range(proc_dim))
    idx_img = list(range(proc_dim, proc_dim + Xi.shape[1]))
    idx_fixed = [proc_dim + i for i in FIXED_IMG if i < Xi.shape[1]]

    idxs = np.arange(len(y))
    train_idx, test_idx = train_test_split(idxs, test_size=0.2, random_state=SEED)
    print(f"Train: {len(train_idx)}, Test: {len(test_idx)} (seed={SEED})\n")

    Xtr = Xf[train_idx]
    Xte = Xf[test_idx]
    ys = y[:, 0]
    ue = y[:, 1]

    # ---- Fig 6a/c: yield strength (process-only vs PCA+process) ----
    print("=" * 50)
    print("Yield strength: PCA on image features + process parameters")
    print("=" * 50)
    ytr_ys, yte_ys = ys[train_idx], ys[test_idx]

    img_pipe = Pipeline([("scaler", StandardScaler()),
                         ("pca", PCA(n_components=PCA_COMPONENTS, svd_solver="full"))])
    prep_ys = ColumnTransformer([("proc_scale", StandardScaler(), idx_proc),
                                 ("img_pca", img_pipe, idx_img)])
    pipe_ys = Pipeline([("prep", prep_ys),
                        ("svr", SVR(kernel="rbf", C=1, epsilon=0.05, gamma="scale"))])
    model_ys = TransformedTargetRegressor(regressor=pipe_ys, transformer=StandardScaler())
    model_ys.fit(Xtr, ytr_ys)
    yptr_ys = model_ys.predict(Xtr)
    ypte_ys = model_ys.predict(Xte)
    r2tr_ys = r2_score(ytr_ys, yptr_ys)
    r2te_ys = r2_score(yte_ys, ypte_ys)
    print(f"YS: Train R2={r2tr_ys:.3f}  Test R2={r2te_ys:.3f}")
    plot_parity(ytr_ys, yptr_ys, yte_ys, ypte_ys, r2tr_ys, r2te_ys,
                "Experimental true values (MPa)", "Predicted values (MPa)",
                "YieldStrength_80_20_Split_PCA.png")

    # ---- Fig 6d/f: elongation (process-only vs fixed image features) ----
    print("=" * 50)
    print("Uniform elongation: fixed image features + process parameters")
    print("=" * 50)
    ytr_ue, yte_ue = ue[train_idx], ue[test_idx]

    prep_ue = ColumnTransformer([("proc_scale", StandardScaler(), idx_proc),
                                 ("img_scale", StandardScaler(), idx_fixed)])
    pipe_ue = Pipeline([("prep", prep_ue),
                        ("svr", SVR(kernel="rbf", C=0.7, epsilon=0.1, gamma="scale"))])
    model_ue = TransformedTargetRegressor(regressor=pipe_ue, transformer=StandardScaler())
    model_ue.fit(Xtr, ytr_ue)
    yptr_ue = model_ue.predict(Xtr)
    ypte_ue = model_ue.predict(Xte)
    r2tr_ue = r2_score(ytr_ue, yptr_ue)
    r2te_ue = r2_score(yte_ue, ypte_ue)
    print(f"UE: Train R2={r2tr_ue:.3f}  Test R2={r2te_ue:.3f}")
    plot_parity(ytr_ue, yptr_ue, yte_ue, ypte_ue, r2tr_ue, r2te_ue,
                "Experimental true values (%)", "Predicted values (%)",
                "Elongation_80_20_Split_FixedParams.png")

    # ---- Ablation: yield strength, process parameters only ----
    print("=" * 50)
    print("YS ablation: process parameters only")
    print("=" * 50)
    prep_ab_ys = ColumnTransformer([("proc_scale", StandardScaler(), idx_proc)])
    pipe_ab_ys = Pipeline([("prep", prep_ab_ys),
                           ("svr", SVR(kernel="rbf", C=1, epsilon=0.05, gamma="scale"))])
    model_ab_ys = TransformedTargetRegressor(regressor=pipe_ab_ys, transformer=StandardScaler())
    model_ab_ys.fit(Xtr, ytr_ys)
    yptr3 = model_ab_ys.predict(Xtr)
    ypte3 = model_ab_ys.predict(Xte)
    r2tr3 = r2_score(ytr_ys, yptr3)
    r2te3 = r2_score(yte_ys, ypte3)
    print(f"YS ablation: Train R2={r2tr3:.3f}  Test R2={r2te3:.3f}")
    plot_parity(ytr_ys, yptr3, yte_ys, ypte3, r2tr3, r2te3,
                "Experimental true values (MPa)", "Predicted values (MPa)",
                "YS_Ablation_ProcessOnly.png")

    # ---- Ablation: elongation, process parameters only ----
    print("=" * 50)
    print("UE ablation: process parameters only")
    print("=" * 50)
    prep_ab_ue = ColumnTransformer([("proc_scale", StandardScaler(), idx_proc)])
    pipe_ab_ue = Pipeline([("prep", prep_ab_ue),
                           ("svr", SVR(kernel="rbf", C=0.7, epsilon=0.1, gamma="scale"))])
    model_ab_ue = TransformedTargetRegressor(regressor=pipe_ab_ue, transformer=StandardScaler())
    model_ab_ue.fit(Xtr, ytr_ue)
    yptr4 = model_ab_ue.predict(Xtr)
    ypte4 = model_ab_ue.predict(Xte)
    r2tr4 = r2_score(ytr_ue, yptr4)
    r2te4 = r2_score(yte_ue, ypte4)
    print(f"UE ablation: Train R2={r2tr4:.3f}  Test R2={r2te4:.3f}")
    plot_parity(ytr_ue, yptr4, yte_ue, ypte4, r2tr4, r2te4,
                "Experimental true values (%)", "Predicted values (%)",
                "UE_Ablation_ProcessOnly.png")

    print("=" * 50)
    print(f"Done! 4 figures (seed={SEED}):")
    print("1. YieldStrength_80_20_Split_PCA.png")
    print("2. Elongation_80_20_Split_FixedParams.png")
    print("3. YS_Ablation_ProcessOnly.png")
    print("4. UE_Ablation_ProcessOnly.png")
    print("=" * 50)


if __name__ == "__main__":
    main()
