# High-temperature titanium alloy design via microstructure-centered multimode machine learning

Official code for the paper *"High-temperature titanium alloy design via microstructure-centered multimode machine learning"*

This repository implements a microstructure-aware process–structure–property framework for a near-α high-temperature cast titanium alloy under a severe small-sample constraint (25 labeled heat-treatment conditions):

1. A **conditional DDPM** generates 512×512 BSE micrographs conditioned on four heat-treatment parameters (solution temperature `T1`, solution time `t1`, aging temperature `T2`, aging time `t2`).
2. An ImageNet-pretrained **DenseNet121** extracts 3072-dimensional microstructural descriptors.
3. **Support vector regression (SVR)** fuses the descriptors with the process parameters to predict high-temperature yield strength and uniform elongation.
4. A **multi-objective genetic algorithm (NSGA-II)** navigates the strength–ductility Pareto front; the optimized schedules are fed back into the DDPM for microstructure validation.
5. Generated microstructures are quantitatively validated via **phase-width distributions, two-point correlation functions, and GLCM texture metrics**.


---

## Repository structure

```
.
├── config.py                      # shared paths and constants (edit before running)
├── common/
│   ├── ddpm.py                    # shared DDPM U-Net, EMA, diffusion schedule
│   └── densenet.py                # shared DenseNet121 extractor + 3072-d descriptor
├── ddpm/
│   └── train_ddpm.py              # train the conditional DDPM (Fig. 3, Fig. 4a)
├── features/
│   └── densenet_feature_extraction.py   # extract microstructural descriptors
├── regression/
│   ├── svr_nested_loo.py          # nested LOO cross-validation + hyperparameter search
│   ├── svr_final_deploy.py        # train & save the final deployment models
│   └── ablation_8_2.py            # 8:2 split + ablation (Fig. 6)
├── optimization/
│   ├── virtual_lab.py             # DDPM → DenseNet → SVR evaluation pipeline
│   └── nsga2_optimizer.py         # NSGA-II multi-objective optimization (Fig. 7)
├── microstructure_analysis/
│   ├── width_extraction.py        # α/β phase width distributions (Fig. 5b, c)
│   ├── s2_curve.py                # two-point correlation S2(r) (Fig. 5d)
│   └── glcm_feature.py            # GLCM contrast/homogeneity, local variance, Lc (Fig. 5e–h)
├── requirements.txt
└── LICENSE
```

## Script ↔ paper figure mapping

| Script | Purpose | Figure |
|---|---|---|
| `ddpm/train_ddpm.py` | Train the conditional DDPM (loss curve + checkpoints) | Fig. 3, Fig. 4(a) |
| `features/densenet_feature_extraction.py` | Extract the 3072-d descriptors from real & generated images | Fig. 1(b) |
| `regression/svr_nested_loo.py` | Nested LOO CV + consensus hyperparameter selection | Fig. 6 methodology |
| `regression/svr_final_deploy.py` | Train and save the full-dataset deployment models | Fig. 1(b) |
| `regression/ablation_8_2.py` | 8:2 split predictions + process-only ablation | Fig. 6(a–f) |
| `optimization/virtual_lab.py` | DDPM → DenseNet → SVR evaluation pipeline (library) | Fig. 1(c) |
| `optimization/nsga2_optimizer.py` | NSGA-II Pareto-front search + hypervolume | Fig. 1(c), Fig. 7 |
| `microstructure_analysis/width_extraction.py` | α-lath width & β-phase thickness distributions | Fig. 5(b, c) |
| `microstructure_analysis/s2_curve.py` | Two-point correlation function S₂(r) | Fig. 5(d) |
| `microstructure_analysis/glcm_feature.py` | GLCM contrast/homogeneity, local variance, Lc | Fig. 5(e–h) |

---

## Installation

Python 3.8 is recommended. A CUDA-capable GPU is required for DDPM training and for the NSGA-II loop (each candidate requires DDPM sampling).

```bash
git clone <repo-url>
cd <repo-name>
pip install -r requirements.txt
```

## Data and pretrained weights

Data files and model weights are **not** included in this repository. Before running the pipeline you need:

| Item | Used by | Notes |
|---|---|---|
| Training micrographs + `label.csv` | `ddpm/train_ddpm.py` | 512×512 BSE patches with the 4 process labels |
| Test micrographs + `label_test.csv` | `ddpm/train_ddpm.py` | unseen conditions for the held-out loss curve |
| 1024×1024 experimental images + `label_performance.csv` | `features/densenet_feature_extraction.py` | columns: `filename, T1, t1, T2, t2, Yield_Strength, Elongation` |
| Generated images (per condition) | `features/densenet_feature_extraction.py` | named `{T1}_{t1}_{T2}_{t2}_sample{i}.png` |
| `densenet121-a639ec97.pth` | feature extraction & virtual lab | ImageNet-pretrained DenseNet121 weights |
| DDPM checkpoint (EMA, epoch 800) | `optimization/virtual_lab.py` | `ddpm_512_epoch_800.pth` |
| `initial_para.csv` | `optimization/nsga2_optimizer.py` | columns: `T1, t1, T2, t2, Yield_Strength, Elongation` |
| ilastik segmentation masks (`.h5`) | `microstructure_analysis/width_extraction.py`, `s2_curve.py` | real and generated folders |
| Grayscale images (`.png`/`.tif`) | `microstructure_analysis/glcm_feature.py` | `real_images/` + `generated_images/` per condition |

All paths are centralized in [`config.py`](config.py) — edit `DATA_ROOT` (and the analysis-script path variables) to point to your own locations.

## Configuration

[`config.py`](config.py) holds the machine-specific paths and the shared physical/model constants (image size, diffusion steps, process bounds, descriptor dimension). The microstructure-analysis scripts (`width_extraction.py`, `s2_curve.py`, `glcm_feature.py`) are standalone and keep their own path variables at the top of each file.

## Usage

### 1. Train the conditional DDPM

```bash
python ddpm/train_ddpm.py
```

Checkpoints and the loss curve are written to `CHECKPOINT_DIR`. The EMA checkpoint at epoch 800 is used later for sampling.

### 2. Extract DenseNet121 descriptors

```bash
python features/densenet_feature_extraction.py
```

Writes `X_features.npy`, `Y_labels.npy`, and `X_processes.npy` to `FEATURE_DIR`.

### 3. Nested LOO cross-validation (model selection)

```bash
python regression/svr_nested_loo.py
```

Reports the unbiased LOO metrics, selects the consensus hyperparameters, and saves the intermediate deployment models (`DEPLOY_*.pkl`) plus the feature-stability table.

### 4. Train the final deployment models

```bash
python regression/svr_final_deploy.py
```

Saves `Final_Yield_Strength.pkl` and `Final_Elongation.pkl` (used by the virtual lab) together with the PCA scree plot and parity plots.

### 5. 8:2 split + ablation (Fig. 6)

```bash
python regression/ablation_8_2.py
```

### 6. NSGA-II multi-objective optimization (Fig. 7)

```bash
python optimization/nsga2_optimizer.py
```

Requires the trained DDPM checkpoint, the DenseNet121 weights, and the two deployed SVR models. To restart from scratch, delete `nsga2_state.pkl` in `NSGA2_OUTPUT_DIR`.

### 7. Microstructure validation (Fig. 5)

```bash
python microstructure_analysis/width_extraction.py   # Fig. 5(b, c)
python microstructure_analysis/s2_curve.py           # Fig. 5(d)
python microstructure_analysis/glcm_feature.py       # Fig. 5(e–h)
```

---

## Notes on reproducibility

* All model definitions are kept in `common/` so that the training and inference code paths cannot drift from each other.
* The DDPM trains for **1000 epochs** with a 200-epoch linear warm-up and cosine annealing (as reported in the paper); the EMA checkpoint at epoch 800 is retained for inference.
* Real/generated descriptors are fused with a weighting ratio of **1.0 : 0.5**.
* Yield strength uses **5 PCA components** of the descriptors; uniform elongation uses the **four stability-selected descriptors** (indices 46, 843, 322, 319).
* NSGA-II uses a population of 20 over 100 generations, with parameters quantized to 5 °C (temperature) and 0.1 h (time).

## License

This project is licensed under the [MIT License](LICENSE).

## Citation

If you use this code in your research, please cite the corresponding paper (update the fields once published):

```bibtex
@article{qin2026high,
  title   = {High-temperature titanium alloy design via microstructure-centered multimodal machine learning},
  author  = {Qin, Hao and Liao, Weijie and Jiang, Yuan and Wang, Jun and Li, Jinshan and Yuan, Ruihao},
  journal = {TODO},
  year    = {TODO},
  doi     = {TODO}
}
```

