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

# Pancreas dataset: pulled from CZ CELLxGENE Census
# Multiple studies provide natural batch structure
MAX_CELLS_PER_DATASET = 5000   # cap per study to keep total ~15K

CELL_TYPE_COL = "cell_type"
BATCH_COL = "batch"
N_HVG = 3000                      # highly variable genes selected for training


# ---------------------------------------------------------------------------
# Data download and preprocessing
# ---------------------------------------------------------------------------

def download_pancreas_data():
    """
    Download Pancreas multi-batch dataset from CZ CELLxGENE Census.
    Multiple studies provide natural batch structure across sequencing protocols.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    combined_path = DATA_DIR / "pancreas_combined.h5ad"
    if combined_path.exists():
        print(f"Pancreas dataset already cached at {combined_path}")
        return combined_path

    import cellxgene_census
    print("Querying CZ CELLxGENE Census for pancreas data...")

    with cellxgene_census.open_soma() as census:
        adata = cellxgene_census.get_anndata(
            census,
            organism="Homo sapiens",
            obs_value_filter=(
                "tissue_general == 'pancreas' and "
                "is_primary_data == True and "
                "cell_type != 'unknown'"
            ),
            obs_column_names=[
                "cell_type", "dataset_id", "assay",
                "tissue", "donor_id",
            ],
            var_column_names=["feature_id", "feature_name"],
        )

    # Set var_names to Ensembl gene IDs (required by Geneformer and scGPT)
    adata.var_names = adata.var["feature_id"].values
    adata.var["gene_name"] = adata.var["feature_name"].values

    print(f"Downloaded {adata.n_obs} cells from {adata.obs['dataset_id'].nunique()} studies")

    # Use dataset_id as batch label (natural multi-study batch structure)
    adata.obs[BATCH_COL] = adata.obs["dataset_id"].astype(str)

    # Harmonize cell type labels to short names
    adata = _harmonize_cell_types(adata)

    # Cap large studies to avoid imbalance
    adatas = []
    for dataset_id, group in adata.obs.groupby(BATCH_COL):
        idx = group.index
        if len(idx) > MAX_CELLS_PER_DATASET:
            rng = np.random.default_rng(RANDOM_SEED)
            idx = rng.choice(idx, MAX_CELLS_PER_DATASET, replace=False)
        adatas.append(adata[idx])
    adata = ad.concat(adatas)
    print(f"After capping: {adata.n_obs} cells, {adata.obs[BATCH_COL].nunique()} batches")

    # Relabel batches as short names
    batch_map = {v: f"batch{i}" for i, v in enumerate(sorted(adata.obs[BATCH_COL].unique()))}
    adata.obs[BATCH_COL] = adata.obs[BATCH_COL].map(batch_map)

    # Basic preprocessing
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)

    # Save raw counts before normalization (needed for Geneformer tokenization)
    adata.obs["n_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()
    raw_path = DATA_DIR / "pancreas_raw.h5ad"
    adata.write_h5ad(raw_path)
    print(f"Saved raw counts: {adata.n_obs} cells → {raw_path}")

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, batch_key=BATCH_COL)

    adata.write_h5ad(combined_path)
    print(f"Saved: {adata.n_obs} cells, {adata.n_vars} genes → {combined_path}")
    return combined_path


def _harmonize_cell_types(adata):
    """Map CL ontology cell type names to short labels (covers 2025 census terms)."""
    mapping = {
        # Standard names
        "pancreatic alpha cell": "alpha",
        "pancreatic beta cell": "beta",
        "pancreatic delta cell": "delta",
        "pancreatic ductal cell": "ductal",
        "pancreatic acinar cell": "acinar",
        "pancreatic pp cell": "gamma",
        "pancreatic polypeptide cell": "gamma",
        "pancreatic stellate cell": "stellate",
        "endothelial cell": "endothelial",
        "macrophage": "macrophage",
        "mast cell": "mast",
        "t cell": "t_cell",
        "schwann cell": "schwann",
        "pancreatic epsilon cell": "epsilon",
        "type b pancreatic cell": "beta",
        # 2025 CZ CELLxGENE Census CL terms
        "pancreatic a cell": "alpha",
        "pancreatic b cell": "beta",
        "pancreatic d cell": "delta",
        "acinar cell": "acinar",
        "pp cell": "gamma",
        "type a enteroendocrine cell": "alpha",  # glucagon-secreting
        "type d enteroendocrine cell": "delta",  # somatostatin-secreting
        "pancreatic endocrine cell": None,       # ambiguous
        "endocrine cell": None,                  # ambiguous
        "stromal cell": "stellate",              # fibroblast-like stroma ≈ stellate
        "glial cell": "schwann",                 # peripheral glia ≈ schwann
        "innate lymphoid cell": "t_cell",        # ILC ≈ lymphoid
        "cd8-positive, alpha-beta t cell": "t_cell",
        "cd4-positive, alpha-beta t cell": "t_cell",
        "b cell": None,                          # exclude non-pancreas
        "plasma cell": None,
        "myeloid cell": "macrophage",
        "classical monocyte": "macrophage",
        "intermediate monocyte": "macrophage",
        "monocyte": "macrophage",
        "dendritic cell": "macrophage",
        "natural killer cell": "t_cell",
        "neutrophil": None,                      # rare, exclude
        "leukocyte": None,                       # ambiguous
        "erythroblast": None,                    # exclude hematopoietic
        "erythroid lineage cell": None,
        "erythroid progenitor cell": None,
        "cord blood hematopoietic stem cell": None,
        "mesenchymal cell": "stellate",
        "mesenchymal stem cell": "stellate",
        "fibroblast": "stellate",
        "smooth muscle cell": "stellate",
        "hepatic stellate cell": "stellate",
        "mesothelial cell": None,
        "enterocyte": None,                      # intestinal, exclude
        "enteric neuron": None,
        "neuron": None,
        "epithelial cell of exocrine pancreas": "ductal",
        "epithelial cell of pancreas": "ductal",
        "epithelial cell": None,                 # too broad
        "endothelial cell of vascular tree": "endothelial",
        "endothelial cell of lymphatic vessel": "endothelial",
        "native cell": None,                     # ambiguous
    }
    col = CELL_TYPE_COL
    adata.obs[col] = adata.obs[col].astype(str).str.lower().str.strip()
    adata.obs[col] = adata.obs[col].map(lambda x: mapping.get(x, x))
    valid = adata.obs[col].notna() & adata.obs[col].ne("unknown")
    removed = (~valid).sum()
    if removed:
        print(f"  Removed {removed} cells with unmapped/ambiguous types")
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

    # Remove rare cell types that can't be stratified (need ≥ 5 members)
    ct_counts = adata.obs[CELL_TYPE_COL].value_counts()
    valid_cts = ct_counts[ct_counts >= 5].index
    adata = adata[adata.obs[CELL_TYPE_COL].isin(valid_cts)].copy()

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
