<h1 align="center">🧬 Class-Conditioned Aggregation of Integrated Gradients<br>for Global Feature Selection in High-Dimensional Biological Data</h1>

<p align="center">Ilán Carretero, Rocío del Amor, Valery Naranjo</p>
<p align="center"><b>Submitted to IEEE Access</b></p>

<br>

<div align="center">
    <img src="assets/IGFS_final_framework.png" alt="IGFS Framework" width="1000">
</div>

---

### TL;DR

<p align="justify">
Feature selection is essential for high-dimensional biological data, where the number of variables often exceeds the number of samples by orders of magnitude. Most deep-learning-based feature selection methods embed selection into model optimization, coupling the retained subset to an architecture and budget. Integrated Gradients offers a post-hoc alternative, but its explanations are local, signed, and class-dependent, making their aggregation into a global selection criterion non-trivial. We introduce <b>Integrated Gradients Feature Selection (IGFS)</b>, a post-hoc framework that computes out-of-fold attributions for correctly classified samples and aggregates them independently for each class. For a budget <i>k</i>, IGFS merges candidates from both class-specific rankings according to attribution magnitude, removes duplicates, and retains the first <i>k</i> unique variables. Additional budgets require only repeating this merging stage, without retraining the neural models or recomputing explanations. We evaluate IGFS on three microarray datasets, six downstream classifiers, and nine selection budgets using held-out test partitions and non-parametric statistical analysis. At <i>k</i>&nbsp;=&nbsp;30, IGFS achieves the highest average performance across all dataset&ndash;metric combinations, with dataset-specific AUC gains ranging from 2.78 to 5.69 percentage points over the strongest competing deep-learning-based selector. Across budgets, IGFS obtains the best average rank and the most consistent predictive performance among the evaluated methods.
</p>

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Method Overview](#method-overview)
- [Setup](#setup)
  - [Docker (Recommended)](#option-a-docker-recommended)
  - [Conda](#option-b-conda)
- [Data](#data)
  - [Supported Datasets](#supported-datasets)
  - [Expected Layout](#expected-layout)
- [Running Experiments](#running-experiments)
  - [Stage 1 — Hyperparameter Optimization](#stage-1--hyperparameter-optimization)
  - [Stage 2 — Attribution Extraction](#stage-2--attribution-extraction)
  - [Stage 3 — Class-Conditioned Feature Selection](#stage-3--class-conditioned-feature-selection)
  - [Stage 4 — Downstream Evaluation](#stage-4--downstream-evaluation)
  - [Stage 5 — Visualization](#stage-5--visualization)
- [Output Structure](#output-structure)
- [Experimental Protocol](#experimental-protocol)
- [Citation](#citation)

---

## Repository Structure

```
src/
├── README.md                              # This file
├── assets/                                # Static assets (framework figure)
│
├── data/
│   └── load_data.py                       # Dataset loading, class-name → {0,1} mapping,
│                                          #   cross-validation index files, and the global
│                                          #   experiment grid (feature budgets × seeds)
│
├── features/                              # Stage 2–3: attribution extraction and selection
│   ├── igfs_attr/                         # Baseline regime: fixed epoch budget, hyperparameters
│   │   ├── igfs_attr.py                   #   read from opt_hyper.xlsx
│   │   ├── igfs_attr_utils.py             #   AE+classifier, train/eval loops, IG attribution,
│   │   │                                  #   metrics and per-class attribution wrangling
│   │   ├── main_igfs_attr.py              #   Entry point
│   │   └── requirements_igfs_attr.txt
│   ├── igfs_attr_opt/                     # Optuna hyperparameters + early stopping on val loss
│   ├── igfs_attr_opt_AUC/                 # Early stopping on val AUC + ReduceLROnPlateau
│   │   ├── *_AUC.py                       #   colon / leukemia configuration
│   │   └── *_AUC_crohn.py                 #   crohn configuration (larger input dimensionality)
│   ├── igfs_attr_opt_val_loss_auc/        # Joint criterion: val AUC ↑ AND val loss ↓,
│   │                                      #   with a 500-epoch warm-up before checkpointing
│   ├── igfs_types/                        # Class-conditioned aggregation (core contribution)
│   │   ├── igfs_types.py                  #   Aggregation operators (mean / median / mode) and
│   │   │                                  #   class-fusion strategies (pos / neg / pos_neg /
│   │   │                                  #   pos_neg_mod)
│   │   ├── main_igfs_types.py             #   Entry point over correctly-classified samples
│   │   └── main_igfs_types_full.py        #   Entry point over all validation samples
│   ├── random/                            # Random-subset baseline under the same grid
│   └── cae_s, cae_u, fsnet, snel/         # SoA competitors (git-ignored; obtain them from the
│                                          #   authors' public repositories)
│
├── models/
│   ├── IGFS_opt/                          # Stage 1: Optuna search + verification runs
│   │   ├── igfs_opt.py                    #   Search space and Optuna objective (mean CV AUC)
│   │   ├── igfs_opt_utils.py              #   Model factory, FastTensorDataLoader, L1/L2
│   │   │                                  #   regularization, train/eval loop
│   │   ├── main_igfs_opt.py               #   Study creation and optimization entry point
│   │   ├── check_igfs_opt*.py             #   Re-train the winning configuration and log the
│   │   │                                  #   full learning curves to MLflow
│   │   └── *_crohn.py                     #   Crohn-specific variants
│   └── ML_models/                         # Stage 4: downstream evaluation of selected subsets
│       ├── ML_models.py                   #   Scaling, feature-subset loading, six classifiers,
│       │                                  #   metric computation and MLflow logging
│       └── main_ML_models.py              #   Entry point
│
└── visualization/                         # Stage 5: figures for the paper
    ├── performance_curves*.py             #   AUC / ACC / F1 vs. number of selected features
    ├── bars_visualization*.py             #   Grouped bar charts per downstream classifier
    ├── igfs_bars_visualization*.py        #   Ablations across aggregation and fusion variants
    ├── final_*_visualization.py           #   Publication-ready, self-contained figure scripts
    │                                      #   (high DPI, bold typography, hatched bars)
    └── check_pos_neg_mod.py               #   Composition analysis of the fused selections
```

---

## Method Overview

The pipeline maps directly onto the three blocks of the framework figure above.

**1. Task-specific neural model.** An autoencoder `f_φ` / `g_θ` is trained jointly with a classification head `h_ψ` on the latent code `z_i`, optimizing a weighted sum of a reconstruction loss (`MSE`) and a classification loss (`BCEWithLogits`, optionally class-weighted). The reconstruction branch acts as a regularizer that keeps the latent space informative when the sample-to-feature ratio is extreme. Only the classification branch `F = h_ψ ∘ f_φ` is exposed for attribution.

**2. Out-of-fold feature attribution.** For each of 3 seeds × 5 folds, the trained model is applied to its held-out validation fold and Integrated Gradients (900 steps) is computed on `F`, producing an attribution vector `a_i ∈ ℝ^{n_c}` per sample. Attributions are collected into a matrix `A` (samples × features) and are also filtered to the subset `C_r` of *correctly predicted* samples, so that the ranking is built only from evidence backing correct decisions. Both variants are saved: `acc` (correct only) and `full` (all validation samples).

**3. Class-conditioned feature selection.** `A` is split into `A_0` and `A_1` by ground-truth label. Each block is aggregated into a per-class score vector (`c_0`, `c_1`) and ranked **in opposite directions** — class 0 ascending (most negative evidence first), class 1 descending (most positive evidence first) — yielding two class-conditioned rankings `π^(0)` and `π^(1)`. These are then fused into the final top-`k` selection `S_k`.

Two orthogonal design axes are swept:

| Axis | Option | Behaviour |
|------|--------|-----------|
| **Aggregation** (`selector`) | `mean` | Per-feature mean attribution across the samples of a class |
| | `median` | Per-feature median attribution (robust to attribution outliers) |
| | `mode_mean` | Rank features *within each sample* first, count top-`k` appearances (frequency), then break ties by mean attribution |
| | `mode_median` | Same rank-frequency scheme, ties broken by median attribution |
| **Class fusion** (`type_selector`) | `pos` | Top-`k` from the positive-class ranking only |
| | `neg` | Top-`k` from the negative-class ranking only |
| | `pos_neg` | Balanced 50/50 split, with iterative resolution of features appearing in both rankings |
| | `pos_neg_mod` | **Proposed fusion.** Merge both rankings by attribution magnitude (and frequency for the `mode_*` operators), deduplicate, keep the first `k` unique variables |

The remaining combinations are kept as the ablations reported in the paper; `pos_neg_mod` is the fusion that defines IGFS.

**Why the stages are decoupled.** Stage 2 writes the full attribution matrices to disk and caches one checkpoint per seed × fold; Stage 3 reads only those workbooks. Producing an additional budget `k` therefore costs a single re-run of the merging step — no network is retrained and no explanation is recomputed. This is what makes sweeping nine budgets × four operators × four fusion strategies tractable.

---

## Setup

### Option A: Docker (Recommended)

We use the NVIDIA PyTorch container, which bundles PyTorch, torchvision and CUDA.

1. **Pull and run the container**, mounting your project directory:

```bash
docker run \
  --name igfs \
  --gpus '"device=0"' \
  --ipc=host \
  -it --rm \
  -v /path/to/your/project:/Workspace \
  -w /Workspace \
  nvcr.io/nvidia/pytorch:23.10-py3
```

> **Note:** Replace `/path/to/your/project` with the absolute path to the directory containing `src/`, `data/`, `models/` and `reports/`.

2. **Install the remaining packages** inside the container:

```bash
pip install captum==0.6.0 optuna==3.4.0 mlflow==2.7.1 xgboost==1.7.1 openpyxl==3.1.2 seaborn
```

### Option B: Conda

```bash
conda create --name igfs python=3.8 -y
conda activate igfs
pip install -r features/igfs_attr/requirements_igfs_attr.txt   # attribution extraction
pip install -r models/IGFS_opt/requirements_igfs_opt.txt       # hyperparameter search
pip install -r models/ML_models/requirements_ML_models.txt     # downstream evaluation
pip install matplotlib seaborn cycler                          # visualization
```

Each stage ships its own pinned requirements file so that the heavy PyTorch/Captum stack does not need to be installed just to reproduce the figures.

> **Important:** every script resolves its paths relative to the **project root** (`./data/processed/`, `./models/`, `./reports/figures/`) and appends `./src/data` to `sys.path`. Always launch them from the repository root, not from inside `src/`.

---

## Data

### Supported Datasets

| Dataset | Samples (train / test) | Features | Classes | Source |
|---------|------------------------|----------|---------|--------|
| Colon | 49 / 13 | 2,000 | `normal` / `colon` | [Princeton Oncology](http://genomics-pubs.princeton.edu/oncology/affydata/index.html) |
| Leukemia | 57 / 15 | 7,129 | `ALL` / `AML` | [Kaggle · Gene Expression](https://www.kaggle.com/datasets/crawford/gene-expression) |
| Crohn | 101 / 26 | 22,283 | `normal` / `crohn` | [NCBI GEO · GDS1615](https://www.ncbi.nlm.nih.gov/sites/GDSbrowser?acc=GDS1615) |

The reference publication for each dataset is stored alongside its download URL in `data/external/<dataset>/`.

### Expected Layout

Expression matrices are stored **features × samples** (genes as rows, samples as columns) and transposed on load. Every dataset needs six files:

```
data/processed/
├── opt_hyper.xlsx                  # Per-dataset optimal hyperparameters (sheet: 'hyp_optim')
└── <dataset>/
    ├── X_train_<dataset>.xlsx      # Expression matrix, train split   (genes × samples)
    ├── y_train_<dataset>.xlsx      # Labels as class names, train split
    ├── X_test_<dataset>.xlsx       # Expression matrix, held-out test split
    ├── y_test_<dataset>.xlsx       # Labels as class names, test split
    ├── <dataset>_t_idx_cv.xlsx     # Training indices,   one column per CV fold
    └── <dataset>_v_idx_cv.xlsx     # Validation indices, one column per CV fold
```

The two `*_idx_cv.xlsx` files hold a **precomputed, frozen 5-fold stratified partition** of the training split — one column per fold — so that every method in the benchmark sees exactly the same folds. Columns are padded to equal length with the sentinel value `900`, which is dropped at load time.

To register a new dataset, add its class names to `db_name_classes()` in [data/load_data.py](data/load_data.py) and its encoder geometry to `param_hparam_nn()` in the corresponding `*_utils.py` module.

---

## Running Experiments

The full pipeline is five sequential stages. Stages 1 and 2 require a GPU; stages 3–5 run on CPU in seconds.

### Stage 1 — Hyperparameter Optimization

Optuna searches the autoencoder + classifier configuration, maximizing the **mean validation AUC across the 5 folds**. Results are persisted to a SQLite study so the search can be resumed.

```bash
python src/models/IGFS_opt/main_igfs_opt.py \
  --db crohn \
  --fs_method igfs \
  --n_trials 1000
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--root_data_path` | str | `./data/processed/` | Root of the processed datasets |
| `--db` | str | `crohn` | Dataset: `colon`, `leukemia` or `crohn` |
| `--fs_method` | str | `igfs` | Method tag used in study and output names |
| `--n_trials` | int | `1000` | Number of Optuna trials |

<details>
<summary><b>Search space</b> (click to expand)</summary>

| Hyperparameter | Values |
|----------------|--------|
| `learning_rate` | `1e-3`, `5e-4`, `1e-4`, `5e-5`, `1e-5` |
| `optimizer` | `adam`, `Nadam`, `adamW` |
| `ae_arch` | `small`, `big` (per-dataset encoder geometries) |
| `latent_space` | `8` – `32`, step `8` |
| `lambda_1` / `lambda_2` | L1 / L2 penalties: `0.1`, `0.01`, `0.001`, `1e-4`, `1e-5`, `0` |
| `activation_function` | `relu`, `silu`, `prelu` |
| `batch_normalization` | `true`, `false` |
| `classifier_arch` | `no_hidden`, `hidden` |
| `batch_size` | `0` – `32`, step `8` (`0` = full batch) |
| `weight_recon` / `weight_cl` | `1` – `100`, step `1` (loss balancing) |
| `cl_weights` | `true`, `false` (class-weighted `BCEWithLogitsLoss`) |

</details>

The winning configuration is then hard-coded into `get_params()` in the corresponding `*_utils.py` module and re-trained with full MLflow logging for verification:

```bash
python src/models/IGFS_opt/main_check_igfs_opt_AUC.py --db colon
```

> **Note:** the MLflow tracking URI is hard-coded (`http://158.42.170.77:5000`). Point it at your own server — or at a local `file:./mlruns` store — before running any stage that logs metrics.

### Stage 2 — Attribution Extraction

Trains the model per seed × fold and extracts Integrated Gradients attributions for every validation sample. Four Excel files are written per seed (class 0 / class 1 × `acc` / `full`).

```bash
python src/features/igfs_attr_opt_val_loss_auc/main_igfs_attr_opt_val_loss_auc.py \
  --db colon \
  --fs_method igfs
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--root_data_path` | str | `./data/processed/` | Root of the processed datasets |
| `--root_models_path` | str | `./models/` | Where fold checkpoints are cached |
| `--db` | str | `colon` | Dataset name |
| `--fs_method` | str | `igfs` | Method tag used in output names |

Four early-stopping regimes are provided, since the attribution quality is sensitive to *which* checkpoint the gradients are taken from:

| Module | Model selection criterion |
|--------|---------------------------|
| `features/igfs_attr/` | Fixed epoch budget, no early stopping; hyperparameters read from `opt_hyper.xlsx` |
| `features/igfs_attr_opt/` | Lowest validation loss, patience 500 |
| `features/igfs_attr_opt_AUC/` | Highest validation AUC, patience 500, `ReduceLROnPlateau` |
| `features/igfs_attr_opt_val_loss_auc/` | Highest validation AUC **and** lowest validation loss, 500-epoch warm-up, scheduler active from epoch 1000 |

The three `*_opt*` variants cache the best checkpoint to `models/<fs_method>/<db>/aeE2E_<db>_seed_<s>_fold_<f>.pth` and reuse it on subsequent runs, so re-extracting attributions does not retrain the network.

### Stage 3 — Class-Conditioned Feature Selection

Turns the attribution matrices into ranked feature subsets, sweeping **4 aggregation operators × 4 fusion strategies × 9 budgets × 3 seeds** in a single call.

```bash
python src/features/igfs_types/main_igfs_types.py \
  --db colon \
  --fs_method igfs \
  --igfs_type acc
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--root_data_path` | str | `./data/processed/` | Root of the processed datasets |
| `--db` | str | `colon` | Dataset name |
| `--fs_method` | str | `igfs` | Method tag; must match Stage 2 |
| `--igfs_type` | str | `acc` | `acc` (correctly predicted samples) or `full` (all validation samples) |

Use `main_igfs_types_full.py` for the `full` variant with the original (non-iterative) `pos_neg` fusion.

The **random baseline** covers the same grid:

```bash
python src/features/random/main_random.py --db colon --fs_method random
```

### Stage 4 — Downstream Evaluation

Each selected subset is evaluated on the held-out test split with six classifiers — Gaussian Naive Bayes, RBF-kernel SVC, Random Forest (entropy), k-NN, Logistic Regression (liblinear) and XGBoost. Metrics are logged to MLflow under one experiment per (dataset, feature-selection method).

```bash
python src/models/ML_models/main_ML_models.py \
  --db colon \
  --fs_method igfs_median_acc_pos_neg_mod
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--root_data_path` | str | `./data/processed/` | Root of the processed datasets |
| `--db` | str | `colon` | Dataset name |
| `--fs_method` | str | `igfs_mean_acc_neg` | Name of the selection directory to evaluate |

`--fs_method` names the subdirectory under `data/processed/<db>/feature_importance/` and follows the pattern `igfs_<selector>_<igfs_type>_<type_selector>`, e.g. `igfs_mode_median_acc_pos_neg`. Passing `--fs_method all` skips selection and trains on the complete feature set, giving the no-selection upper reference.

### Stage 5 — Visualization

Results exported from MLflow to `data/processed/<db>/results/*.csv` are turned into the paper figures.

```bash
# AUC / ACC vs. number of selected features, IGFS against the SoA selectors
python src/visualization/performance_curves_all.py --db all

# Per-classifier bar charts comparing aggregation operators or fusion strategies
python src/visualization/igfs_bars_visualization.py --db all --comparison selector --vars 30

# Publication-ready versions (500 dpi, bold typography, hatched bars)
python src/visualization/final_igfs_bars_visualization.py --db colon --comparison selector
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--db` | str | varies | Dataset, or `all` to pool the three benchmarks |
| `--vars` | int | `30` | Feature budget to slice for the bar charts |
| `--comparison` | str | `selector` | `selector`, `type`, `samples` or `all_rand_igfs` |
| `--type` | str | `median` | Aggregation operator to hold fixed |
| `--samples` | str | `acc` | Sample subset to hold fixed (`acc` / `full`) |

Figures are written to `reports/figures/`.

---

## Output Structure

```
project_root/
├── data/processed/<dataset>/
│   ├── feature_importance/
│   │   ├── igfs_attr/                            # Stage 2 — raw attribution matrices
│   │   │   └── <db>_igfs_{acc,full}_seed_<s>_class_{0,1}.xlsx
│   │   ├── igfs_<selector>_<type>_<fusion>/      # Stage 3 — ranked feature subsets
│   │   │   └── <db>_igfs_<selector>_<type>_<fusion>_fi_seed_<s>_n_vars_<k>.xlsx
│   │   └── random/                               # Random baseline, same naming scheme
│   ├── results/
│   │   └── <db>_results_*.csv                    # Stage 4 — metrics exported from MLflow
│   └── artifacts/
│       └── predictions.txt                       # Per-fold predictions logged as an MLflow artifact
│
├── models/<fs_method>/<dataset>/
│   ├── aeE2E_<db>_seed_<s>_fold_<f>.pth          # Best checkpoint per seed × fold
│   └── opt/<db>_<fs_method>_model_optimization_AUC.db   # Optuna study (SQLite)
│
└── reports/figures/
    ├── fs_curves_<db>.png                        # Performance vs. number of features
    ├── ML_models_<db>.png                        # Per-classifier bar charts
    └── igfs_curves_<db>.png                      # IGFS ablation curves
```

| Artifact | Contents |
|----------|----------|
| `igfs_attr/*.xlsx` | One row per feature, one column per validation sample (`obs_<id>_cv_<fold>`), plus the `variable` key. Class 0 and class 1 are stored separately, in `acc` and `full` variants |
| `igfs_<selector>_<type>_<fusion>/*.xlsx` | `VARIABLES` and `SCORE` columns (plus `FREQUENCY` for the `mode_*` operators), one file per seed × feature budget |
| `results/*.csv` | ACC, SEN, SPE, PPV, NPV, F1 and AUC per (dataset, selection method, seed, budget, classifier) |
| `*.pth` | Autoencoder + classifier weights at the selected checkpoint |
| `*.db` | Full Optuna trial history, inspectable with `optuna-dashboard` |

---

## Experimental Protocol

| Setting | Value |
|---------|-------|
| Seeds | `0`, `1`, `2` — full pipeline repeated per seed |
| Cross-validation | Frozen 5-fold stratified split of the training set |
| Feature budgets | `10, 20, 30, 40, 50, 75, 100, 150, 200` |
| Attribution | Integrated Gradients (Captum), 900 steps, zero baseline |
| Preprocessing | `MinMaxScaler` throughout Stages 1, 2 and 4 (the decoder ends in a sigmoid, so inputs must live in `[0, 1]`), fitted on training data only. The two earliest Stage 2 regimes — `igfs_attr` and `igfs_attr_opt` — instead use `StandardScaler` |
| Downstream classifiers | NB, SVC (RBF), Random Forest, k-NN, Logistic Regression, XGBoost |
| Reported metrics | ACC, SEN, SPE, PPV, NPV, F1, AUC on the untouched test split |

The seed list and the feature-budget grid are defined once in `n_seeds()` and `n_vars_to_select()` in [data/load_data.py](data/load_data.py); changing them there propagates to every stage.

---

## Citation

```bibtex
@article{carretero2026igfs,
  title   = {Class-Conditioned Aggregation of Integrated Gradients for Global
             Feature Selection in High-Dimensional Biological Data},
  author  = {Carretero, Il{\'a}n and del Amor, Roc{\'i}o and Naranjo, Valery},
  journal = {Submitted to IEEE Access},
  year    = {2026}
}
```