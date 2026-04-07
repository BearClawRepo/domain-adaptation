"""
Domain adaptation prepare script. Fixed — do not modify.
Downloads and preprocesses the Pancreas multi-batch scRNA-seq benchmark dataset.
Provides the evaluation harness (evaluate_macro_f1).

Usage: uv run prepare.py
"""

import os
import sys
import hashlib
import numpy as np
import scanpy as sc
import anndata as ad
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

# ---------------------------------------------------------------------------
# Constants (fixed — do not modify)
# ---------------------------------------------------------------------------

CACHE_DIR = Path.home() / ".cache" / "domain-adaptation"
DATA_DIR = CACHE_DIR / "pancreas"
MODEL_DIR = CACHE_DIR / "models"
TIME_BUDGET_MINUTES = 30          # wall-clock training time budget
RANDOM_SEED = 42
TEST_FRACTION = 0.2               # held-out test split (stratified)
VAL_FRACTION = 0.1                # validation split for early stopping

# Pancreas dataset: 5 sequencing protocols, ~14K cells, 13 cell types
PANCREAS_DATASETS = {
    "baron":      "https://figshare.com/ndownloader/files/36954159",  # baron_human.h5ad
    "muraro":     "https://figshare.com/ndownloader/files/36954162",  # muraro.h5ad
    "segerstolpe":"https://figshare.com/ndownloader/files/36954165",  # segerstolpe.h5ad
    "wang":       "https://figshare.com/ndownloader/files/36954168",  # wang.h5ad
    "xin":        "https://figshare.com/ndownloader/files/36954171",  # xin.h5ad
}

CELL_TYPE_COL = "cell_type"
BATCH_COL = "batch"
N_HVG = 3000                      # highly variable genes selected for training


# ---------------------------------------------------------------------------
# Data download and preprocessing
# ---------------------------------------------------------------------------

def download_pancreas_data():
    """Download Pancreas multi-batch dataset if not cached."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    combined_path = DATA_DIR / "pancreas_combined.h5ad"
    if combined_path.exists():
        print(f"Pancreas dataset already cached at {combined_path}")
        return combined_path

    import urllib.request
    adatas = []
    for name, url in PANCREAS_DATASETS.items():
        local_path = DATA_DIR / f"{name}.h5ad"
        if not local_path.exists():
            print(f"Downloading {name}...")
            urllib.request.urlretrieve(url, local_path)
        adata = sc.read_h5ad(local_path)
        adata.obs[BATCH_COL] = name
        adata.obs_names = [f"{name}_{i}" for i in range(len(adata))]
        adatas.append(adata)
        print(f"  {name}: {adata.n_obs} cells, {adata.n_vars} genes")

    print("Concatenating datasets...")
    combined = ad.concat(adatas, join="inner", label=BATCH_COL)
    combined.obs[BATCH_COL] = combined.obs[BATCH_COL]

    # Standardize cell type labels across batches
    combined = _harmonize_cell_types(combined)

    # Basic preprocessing
    sc.pp.filter_cells(combined, min_genes=200)
    sc.pp.filter_genes(combined, min_cells=3)
    sc.pp.normalize_total(combined, target_sum=1e4)
    sc.pp.log1p(combined)
    sc.pp.highly_variable_genes(combined, n_top_genes=N_HVG, batch_key=BATCH_COL)

    combined.write_h5ad(combined_path)
    print(f"Saved combined dataset: {combined.n_obs} cells, {combined.n_vars} genes → {combined_path}")
    return combined_path


def _harmonize_cell_types(adata):
    """Map dataset-specific cell type names to a common vocabulary."""
    mapping = {
        # Alpha cells
        "alpha": "alpha", "PP": "alpha",
        # Beta cells
        "beta": "beta",
        # Delta cells
        "delta": "delta",
        # Ductal
        "ductal": "ductal",
        # Acinar
        "acinar": "acinar",
        # Gamma/PP
        "gamma": "gamma", "pp": "gamma",
        # Stellate
        "stellate": "stellate", "PSC": "stellate",
        # Endothelial
        "endothelial": "endothelial",
        # Immune
        "macrophage": "macrophage", "mast": "mast",
        "t_cell": "t_cell", "schwann": "schwann",
        # Epsilon
        "epsilon": "epsilon",
    }
    col = CELL_TYPE_COL
    if col not in adata.obs.columns:
        # Try common alternative names
        for alt in ["celltype", "cell_type1", "CellType", "Celltype"]:
            if alt in adata.obs.columns:
                adata.obs[col] = adata.obs[alt]
                break
    adata.obs[col] = adata.obs[col].astype(str).str.lower().str.strip()
    adata.obs[col] = adata.obs[col].map(lambda x: mapping.get(x, x))
    # Remove cells with unmapped/rare types
    valid = adata.obs[col].isin(mapping.values())
    print(f"  Removed {(~valid).sum()} cells with unmapped cell types")
    return adata[valid].copy()


def load_pancreas_splits():
    """
    Load Pancreas dataset and return (train, val, test) AnnData splits.
    Split is stratified by cell type, fixed seed.
    Test split is held-out — evaluate only at the end.
    """
    combined_path = DATA_DIR / "pancreas_combined.h5ad"
    if not combined_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {combined_path}. Run `uv run prepare.py` first."
        )
    adata = sc.read_h5ad(combined_path)
    labels = adata.obs[CELL_TYPE_COL].values

    # Stratified split: train/val/test
    idx = np.arange(len(adata))
    idx_trainval, idx_test = train_test_split(
        idx, test_size=TEST_FRACTION, stratify=labels, random_state=RANDOM_SEED
    )
    labels_trainval = labels[idx_trainval]
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=VAL_FRACTION / (1 - TEST_FRACTION),
        stratify=labels_trainval,
        random_state=RANDOM_SEED,
    )
    return adata[idx_train], adata[idx_val], adata[idx_test]


# ---------------------------------------------------------------------------
# Evaluation harness (fixed — do not modify)
# ---------------------------------------------------------------------------

def evaluate_macro_f1(y_true, y_pred):
    """
    Primary evaluation metric: macro-averaged F1 score.
    y_true, y_pred: array-like of string cell type labels.
    Returns float in [0, 1]. Higher is better.
    """
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def evaluate_accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def print_results(macro_f1, accuracy, training_minutes, model_name, method_name,
                  n_trainable_params):
    """Print standardized results block."""
    print()
    print("---")
    print(f"macro_f1:           {macro_f1:.6f}")
    print(f"accuracy:           {accuracy:.6f}")
    print(f"training_minutes:   {training_minutes:.1f}")
    print(f"model:              {model_name}")
    print(f"method:             {method_name}")
    print(f"n_trainable_params: {n_trainable_params:,}")
    print("---")


# ---------------------------------------------------------------------------
# Main: one-time setup
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Setting up domain-adaptation environment...")
    print(f"Cache directory: {CACHE_DIR}")
    print()

    # Download and preprocess data
    print("=== Pancreas Dataset ===")
    path = download_pancreas_data()

    # Verify splits
    train, val, test = load_pancreas_splits()
    print(f"\nSplit sizes:")
    print(f"  Train: {len(train)} cells")
    print(f"  Val:   {len(val)} cells")
    print(f"  Test:  {len(test)} cells (held out)")
    print(f"\nCell types ({CELL_TYPE_COL}):")
    for ct, count in train.obs[CELL_TYPE_COL].value_counts().items():
        print(f"  {ct}: {count}")
    print(f"\nBatches ({BATCH_COL}):")
    for b, count in train.obs[BATCH_COL].value_counts().items():
        print(f"  {b}: {count}")

    print("\n✓ Setup complete. Run `uv run adapt.py` to start experiments.")
