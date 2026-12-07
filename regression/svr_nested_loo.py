"""Nested leave-one-out (LOO) cross-validation for the SVR property models.

This script reproduces the model-selection methodology behind Fig. 6:

  * Yield strength  : standardize + PCA (5 components) + inner 3-fold grid
                      search for the SVR hyperparameters (C, gamma, epsilon).
  * Uniform elongation: stability-based random-forest feature screening inside
                      each LOO fold, then inner 3-fold grid search for SVR.

For each target it (i) reports the unbiased LOO predictions, (ii) selects the
most frequent ("consensus") hyperparameters across folds, and (iii) trains the
final deployment model on the full dataset with those consensus parameters.

Run from the repository root:

    python regression/svr_nested_loo.py
"""
import os
import sys
import warnings
from collections import Counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneOut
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

# PCA dimension for the yield-strength descriptors.
MAX_PCA_COMPONENTS = 5

# Random-forest feature screening for uniform elongation.
MAX_RF_FEATURES_PER_LOO = 10
MAX_RF_FEATURES_FINAL = 6
MIN_OCCURRENCE = 20  # keep descriptors selected in >= 20 of the 25 LOO folds
RF_ESTIMATORS = 500
RF_STABILITY_SEEDS = [0, 42, 123, 2024, 9999]

# Real/generated fusion weights.
REAL_WEIGHT = 1.0
GEN_WEIGHT = 0.5


def load_and_fuse_data():
    """Load extracted features and fuse the real/generated rows per condition.

    Each process condition may appear twice (one real row, one generated row);
    those pairs are merged with the real/generated weighting ratio. Conditions
    appearing once are used as-is.
    """
    X_img_raw = np.load(os.path.join(DATA_DIR, "X_features.npy"))
    y_raw = np.load(os.path.join(DATA_DIR, "Y_labels.npy"))
    X_proc_raw = np.load(os.path.join(DATA_DIR, "X_processes.npy"))

    print(f"Loaded {X_proc_raw.shape[0]} raw samples.")

    X_img_fused, y_fused, X_proc_fused = [], [], []
    for proc in np.unique(X_proc_raw, axis=0):
        idx = np.where((X_proc_raw == proc).all(axis=1))[0]
        if len(idx) == 2:
            real_idx, gen_idx = idx[0], idx[1]
            merged = (X_img_raw[real_idx] * REAL_WEIGHT + X_img_raw[gen_idx] * GEN_WEIGHT) / (
                REAL_WEIGHT + GEN_WEIGHT
            )
            X_img_fused.append(merged)
            y_fused.append(y_raw[real_idx])
            X_proc_fused.append(proc)
        elif len(idx) == 1:
            X_img_fused.append(X_img_raw[idx[0]])
            y_fused.append(y_raw[idx[0]])
            X_proc_fused.append(proc)
        else:
            print(f"Warning: condition {proc} appears {len(idx)} times; skipped.")

    X_img = np.array(X_img_fused)
    y = np.array(y_fused)
    X_proc = np.array(X_proc_fused)
    print(f"Fused to {X_proc.shape[0]} independent process samples "
          f"(img {X_img.shape}, labels {y.shape}, process {X_proc.shape}).")
    return X_img, X_proc, y


def nested_loo_strength(X_img, X_proc, y_strength):
    """Nested LOO for yield strength: PCA (5 comps) + inner grid-search SVR."""
    loo = LeaveOneOut()
    y_true_list, y_pred_list = [], []
    best_params_history = []
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=42)

    param_grid = {
        "C": [0.1, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
        "gamma": ["scale"],
        "epsilon": [0.05, 0.1, 0.2, 0.3],
        "kernel": ["rbf"],
    }

    print("Strength: nested LOO started (leakage-free).")
    for fold, (train_idx, test_idx) in enumerate(loo.split(X_img), 1):
        X_img_tr_raw, X_img_te_raw = X_img[train_idx], X_img[test_idx]
        X_proc_tr, X_proc_te = X_proc[train_idx], X_proc[test_idx]
        y_tr, y_te = y_strength[train_idx], y_strength[test_idx]

        # Standardize image features, then PCA, all fitted on the train fold only.
        scaler_img = StandardScaler()
        X_img_tr_scaled = scaler_img.fit_transform(X_img_tr_raw)
        X_img_te_scaled = scaler_img.transform(X_img_te_raw)

        pca = PCA(n_components=MAX_PCA_COMPONENTS, svd_solver="full")
        X_img_tr = pca.fit_transform(X_img_tr_scaled)
        X_img_te = pca.transform(X_img_te_scaled)

        X_fused_tr = np.hstack([X_img_tr, X_proc_tr])
        X_fused_te = np.hstack([X_img_te, X_proc_te])

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_tr_s = scaler_X.fit_transform(X_fused_tr)
        y_tr_s = scaler_y.fit_transform(y_tr.reshape(-1, 1)).ravel()
        X_te_s = scaler_X.transform(X_fused_te)

        grid = GridSearchCV(SVR(), param_grid, cv=inner_cv,
                            scoring="neg_mean_absolute_error", n_jobs=-1)
        grid.fit(X_tr_s, y_tr_s)
        best = grid.best_estimator_
        best_params_history.append(grid.best_params_.copy())

        y_pred_orig = scaler_y.inverse_transform(
            best.predict(X_te_s).reshape(-1, 1)
        ).ravel()[0]
        print(f"  fold {fold:2d}: true={y_te[0]:.4f} pred={y_pred_orig:.4f} "
              f"|err|={abs(y_te[0] - y_pred_orig):.4f} params={grid.best_params_}")

        y_true_list.append(y_te[0])
        y_pred_list.append(y_pred_orig)

    # Consensus hyperparameters = most frequent combination across folds.
    param_combos = [(p["C"], p["gamma"], p["epsilon"]) for p in best_params_history]
    (consensus_C, consensus_gamma, consensus_epsilon), consensus_freq = Counter(
        param_combos
    ).most_common(1)[0]
    print(f"\nStrength LOO consensus parameters: C={consensus_C}, gamma={consensus_gamma}, "
          f"epsilon={consensus_epsilon} ({consensus_freq}/{len(best_params_history)} folds).")

    # Final deployment model trained on the full dataset with consensus params.
    scaler_img_final = StandardScaler()
    X_img_scaled_final = scaler_img_final.fit_transform(X_img)
    pca_final = PCA(n_components=MAX_PCA_COMPONENTS, svd_solver="full")
    X_img_pca_final = pca_final.fit_transform(X_img_scaled_final)
    print(f"  full-data PCA cumulative explained variance: "
          f"{np.sum(pca_final.explained_variance_ratio_):.4f}")

    X_fused_all = np.hstack([X_img_pca_final, X_proc])
    scaler_X_final = StandardScaler()
    scaler_y_final = StandardScaler()
    X_all_s = scaler_X_final.fit_transform(X_fused_all)
    y_all_s = scaler_y_final.fit_transform(y_strength.reshape(-1, 1)).ravel()

    final_model = SVR(kernel="rbf", C=consensus_C, gamma=consensus_gamma, epsilon=consensus_epsilon)
    final_model.fit(X_all_s, y_all_s)

    return (
        np.array(y_true_list),
        np.array(y_pred_list),
        final_model,
        scaler_X_final,
        scaler_y_final,
        pca_final,
        scaler_img_final,
        (consensus_C, consensus_gamma, consensus_epsilon),
    )


def nested_loo_elongation(X_img, X_proc, y_elongation):
    """Nested LOO for uniform elongation: RF screening + inner grid-search SVR."""
    loo = LeaveOneOut()
    y_true_list, y_pred_list = [], []
    selected_features_history = []
    best_params_history = []
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=42)

    print("Elongation: nested LOO + RF consensus + inner grid-search SVR started.")
    for fold, (train_idx, test_idx) in enumerate(loo.split(X_img), 1):
        X_img_tr, X_img_te = X_img[train_idx], X_img[test_idx]
        X_proc_tr, X_proc_te = X_proc[train_idx], X_proc[test_idx]
        y_tr, y_te = y_elongation[train_idx], y_elongation[test_idx]

        # Multi-seed RF consensus: vote on the top-30 features per seed.
        feature_votes = np.zeros(X_img_tr.shape[1])
        for seed in RF_STABILITY_SEEDS:
            rf = RandomForestRegressor(n_estimators=RF_ESTIMATORS, max_depth=8,
                                       random_state=seed, n_jobs=-1)
            rf.fit(X_img_tr, y_tr)
            top_idx = np.argsort(rf.feature_importances_)[-30:][::-1]
            feature_votes[top_idx] += 1

        consensus_idx = np.where(feature_votes >= 3)[0]
        if len(consensus_idx) > MAX_RF_FEATURES_PER_LOO:
            avg_imp = np.mean([
                RandomForestRegressor(n_estimators=200, random_state=s, max_depth=8,
                                      n_jobs=-1).fit(X_img_tr, y_tr).feature_importances_
                for s in RF_STABILITY_SEEDS[:3]
            ], axis=0)
            consensus_idx = consensus_idx[
                np.argsort(avg_imp[consensus_idx])[-MAX_RF_FEATURES_PER_LOO:][::-1]
            ]
        selected_features_history.append(consensus_idx.copy())

        X_img_tr_sel = X_img_tr[:, consensus_idx]
        X_img_te_sel = X_img_te[:, consensus_idx]
        X_fused_tr = np.hstack([X_img_tr_sel, X_proc_tr])
        X_fused_te = np.hstack([X_img_te_sel, X_proc_te])

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_tr_s = scaler_X.fit_transform(X_fused_tr)
        y_tr_s = scaler_y.fit_transform(y_tr.reshape(-1, 1)).ravel()
        X_te_s = scaler_X.transform(X_fused_te)

        param_grid_elo = {
            "C": [0.1, 0.5, 0.7, 0.9, 1],
            "gamma": ["scale"],
            "epsilon": [0.1, 0.2],
            "kernel": ["rbf"],
        }
        grid = GridSearchCV(SVR(), param_grid_elo, cv=inner_cv,
                            scoring="neg_mean_absolute_error", n_jobs=-1)
        grid.fit(X_tr_s, y_tr_s)
        best_params_history.append(grid.best_params_.copy())

        y_pred_orig = scaler_y.inverse_transform(
            grid.best_estimator_.predict(X_te_s).reshape(-1, 1)
        ).ravel()[0]
        print(f"  fold {fold:2d}: true={y_te[0]:.4f} pred={y_pred_orig:.4f} "
              f"|err|={abs(y_te[0] - y_pred_orig):.4f} params={grid.best_params_}")

        y_true_list.append(y_te[0])
        y_pred_list.append(y_pred_orig)

    # Stability statistics across folds.
    all_selected = np.concatenate(selected_features_history)
    unique, counts = np.unique(all_selected, return_counts=True)
    stability = pd.DataFrame({"feature_idx": unique, "selected_times": counts}) \
        .sort_values("selected_times", ascending=False)
    stability.to_csv(os.path.join(RESULT_DIR, "RF_feature_stability.csv"), index=False)
    print(f"\nRF stability: {len(unique)} features selected at least once; "
          f"{np.sum(counts >= MIN_OCCURRENCE)} kept (>= {MIN_OCCURRENCE} folds).")

    stable_idx = unique[counts >= MIN_OCCURRENCE]
    if len(stable_idx) > MAX_RF_FEATURES_FINAL:
        stable_idx = stable_idx[
            np.argsort(counts[np.isin(unique, stable_idx)])[-MAX_RF_FEATURES_FINAL:][::-1]
        ]
    final_consensus = stable_idx
    print(f"Final stable feature count: {len(final_consensus)}.")

    # Consensus SVR parameters.
    param_combos = [(p["C"], p["gamma"], p["epsilon"]) for p in best_params_history]
    (elo_C, elo_gamma, elo_epsilon) = Counter(param_combos).most_common(1)[0][0]
    print(f"Elongation LOO consensus parameters: C={elo_C}, gamma={elo_gamma}, "
          f"epsilon={elo_epsilon}.")

    # Global importance of the retained features.
    final_importances = np.zeros(X_img.shape[1])
    for seed in RF_STABILITY_SEEDS:
        rf_final = RandomForestRegressor(n_estimators=RF_ESTIMATORS, max_depth=8,
                                         random_state=seed, n_jobs=-1)
        rf_final.fit(X_img, y_elongation)
        final_importances += rf_final.feature_importances_
    final_importances /= len(RF_STABILITY_SEEDS)

    sort_idx = np.argsort(final_importances[final_consensus])[::-1]
    print("Retained elongation features (by global importance):")
    for rank, feat_idx in enumerate(final_consensus[sort_idx], 1):
        times_selected = counts[unique == feat_idx][0]
        print(f"  rank {rank}: idx {feat_idx:4d} | importance "
              f"{final_importances[feat_idx]:.4f} | selected {times_selected}/{len(X_img)} folds")

    # Final deployment model on the full dataset with consensus params.
    X_img_sel_final = X_img[:, final_consensus]
    X_fused_final = np.hstack([X_img_sel_final, X_proc])
    scaler_X_final = StandardScaler()
    scaler_y_final = StandardScaler()
    X_s_final = scaler_X_final.fit_transform(X_fused_final)
    y_s_final = scaler_y_final.fit_transform(y_elongation.reshape(-1, 1)).ravel()

    final_svr = SVR(kernel="rbf", C=elo_C, gamma=elo_gamma, epsilon=elo_epsilon)
    final_svr.fit(X_s_final, y_s_final)

    return (
        np.array(y_true_list),
        np.array(y_pred_list),
        final_svr,
        scaler_X_final,
        scaler_y_final,
        final_consensus,
        selected_features_history,
        (elo_C, elo_gamma, elo_epsilon),
    )


def evaluate_and_plot(y_true, y_pred, target_name, model_name, save_dir):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n[{model_name}] {target_name}: R2={r2:.4f}, MAE={mae:.4f}, RMSE={rmse:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, c="steelblue", edgecolors="k", s=100, alpha=0.8, zorder=3)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax1.plot(lim, lim, "r--", lw=2, zorder=2)
    ax1.set_xlabel("True Value", fontsize=12)
    ax1.set_ylabel("Predicted Value", fontsize=12)
    ax1.set_title(f"{model_name} — {target_name}\nR2={r2:.3f}, MAE={mae:.3f}", fontsize=13)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    residuals = y_true - y_pred
    ax2.hist(residuals, bins=8, color="coral", edgecolor="black", alpha=0.7)
    ax2.axvline(x=0, color="navy", linestyle="--", lw=2)
    ax2.set_xlabel("Residual", fontsize=12)
    ax2.set_ylabel("Frequency", fontsize=12)
    ax2.set_title(f"mu={residuals.mean():.3f}, sigma={residuals.std():.3f}", fontsize=13)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_{target_name}_NESTED.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    return {"R2": r2, "MAE": mae, "RMSE": rmse}


def main():
    X_img, X_proc, y = load_and_fuse_data()
    results = []

    print("\n" + "=" * 60 + "\nTarget 1: Yield Strength (PCA + nested LOO-SVR)\n" + "=" * 60)
    yt_s, yp_s, final_svr, scX_s, scY_s, pca, scImg_s, yield_params = nested_loo_strength(
        X_img, X_proc, y[:, 0]
    )
    metrics_s = evaluate_and_plot(yt_s, yp_s, "Yield_Strength", "SVR", RESULT_DIR)
    results.append({"Model": "SVR(NESTED)", "Target": "Yield_Strength", **metrics_s})
    joblib.dump({
        "model": final_svr, "scaler_X": scX_s, "scaler_y": scY_s,
        "pca": pca, "scaler_img": scImg_s, "process_dim": X_proc.shape[1],
        "consensus_params": yield_params,
    }, os.path.join(RESULT_DIR, "DEPLOY_Yield_Strength.pkl"))

    print("\n" + "=" * 60 +
          "\nTarget 2: Uniform Elongation (nested LOO-RF + inner grid-search SVR)\n" + "=" * 60)
    yt_e, yp_e, final_svr, scX_e, scY_e, final_idx, _, elo_params = nested_loo_elongation(
        X_img, X_proc, y[:, 1]
    )
    metrics_e = evaluate_and_plot(yt_e, yp_e, "Uniform_Elongation", "SVR", RESULT_DIR)
    results.append({"Model": "SVR(NESTED)", "Target": "Uniform_Elongation", **metrics_e})
    joblib.dump({
        "model": final_svr, "scaler_X": scX_e, "scaler_y": scY_e,
        "selected_idx": final_idx, "process_dim": X_proc.shape[1],
        "consensus_params": elo_params,
    }, os.path.join(RESULT_DIR, "DEPLOY_Uniform_Elongation.pkl"))

    print("\n" + "=" * 60 + "\nStrict nested LOO results (25 samples, no leakage)\n" + "=" * 60)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(RESULT_DIR, "nested_loo_results.csv"), index=False)

    print("\nNotes:")
    print("  1. Image features fused as real x 1.0 + generated x 0.5 into 25 samples.")
    print("  2. Nested LOO keeps PCA/RF screening leakage-free; R2 is an unbiased estimate.")
    print("  3. DEPLOY_*.pkl are the final full-data models.")


if __name__ == "__main__":
    main()
