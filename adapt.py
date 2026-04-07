"""
Domain adaptation experiment script. This is the file the agent modifies.
Usage: uv run adapt.py
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import scipy.sparse as sp
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

from prepare import (
    load_pancreas_splits, evaluate_macro_f1, evaluate_accuracy,
    print_results, TIME_BUDGET_MINUTES, MODEL_DIR, CELL_TYPE_COL,
)

# ---------------------------------------------------------------------------
# Experiment Configuration (edit these)
# ---------------------------------------------------------------------------

MODEL_NAME  = "geneformer_v2_104m"    # "hvg_baseline" | "geneformer_v2_104m" | "scgpt" | "scfoundation"
METHOD_NAME = "linear_probe"          # "logistic_regression" | "mlp" | "linear_probe" | "lora" | "full_finetune" | "gene_encoder_prompt" | "dann" | "harmony_mlp"

# Hyperparameters
LEARNING_RATE   = 1e-3
BATCH_SIZE      = 256
MAX_EPOCHS      = 100
LORA_RANK       = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05
LR_MAX_ITER     = 1000    # for sklearn LogisticRegression

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
time_budget_seconds = TIME_BUDGET_MINUTES * 60

device = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)
print(f"Device: {device}")

train_adata, val_adata, test_adata = load_pancreas_splits()

label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_adata.obs[CELL_TYPE_COL])
y_val   = label_encoder.transform(val_adata.obs[CELL_TYPE_COL])
y_test  = label_encoder.transform(test_adata.obs[CELL_TYPE_COL])
n_classes = len(label_encoder.classes_)
print(f"Classes ({n_classes}): {list(label_encoder.classes_)}")

# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------

def get_hvg_features(adata):
    """Extract normalized HVG expression matrix as dense numpy array."""
    hvg_mask = adata.var["highly_variable"]
    X = adata[:, hvg_mask].X
    if sp.issparse(X):
        X = X.toarray()
    return X.astype(np.float32)


def get_hvg_tensors():
    """Return HVG feature tensors for train/val/test."""
    X_train = torch.tensor(get_hvg_features(train_adata))
    X_val   = torch.tensor(get_hvg_features(val_adata))
    X_test  = torch.tensor(get_hvg_features(test_adata))
    return X_train, X_val, X_test


# ---------------------------------------------------------------------------
# Method: HVG + Logistic Regression (non-foundation model baseline)
# ---------------------------------------------------------------------------

def run_logistic_regression():
    """
    Standard scRNA-seq baseline: HVG expression + logistic regression.
    No foundation model. Used as comparison floor in all scRNA-seq papers.
    """
    print("Extracting HVG features...")
    X_train = get_hvg_features(train_adata)
    X_val   = get_hvg_features(val_adata)
    X_test  = get_hvg_features(test_adata)
    print(f"Feature shape: {X_train.shape}")

    t0 = time.time()
    clf = LogisticRegression(
        max_iter=LR_MAX_ITER,
        C=1.0,
        solver="saga",
        multi_class="multinomial",
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )
    clf.fit(X_train, y_train)
    training_minutes = (time.time() - t0) / 60

    val_preds  = clf.predict(X_val)
    test_preds = clf.predict(X_test)

    val_f1  = evaluate_macro_f1(y_val, val_preds)
    macro_f1 = evaluate_macro_f1(y_test, test_preds)
    accuracy = evaluate_accuracy(y_test, test_preds)

    print(f"Val macro F1:  {val_f1:.4f}")
    n_trainable = sum(p.size for p in clf.coef_), 0
    n_trainable = clf.coef_.size + clf.intercept_.size

    return macro_f1, accuracy, training_minutes, n_trainable


# ---------------------------------------------------------------------------
# Method: HVG + MLP
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_classes, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def run_mlp():
    """
    HVG expression + MLP classifier.
    Still no foundation model — tests if non-linear classifier helps over LR.
    """
    X_train, X_val, X_test = get_hvg_tensors()
    input_dim = X_train.shape[1]

    model = MLP(input_dim, hidden_dim=512, n_classes=n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)

    best_val_f1, best_state = 0.0, None
    t0 = time.time()

    for epoch in range(MAX_EPOCHS):
        if time.time() - t0 > time_budget_seconds:
            print(f"Time budget reached at epoch {epoch}")
            break

        model.train()
        perm = torch.randperm(len(X_train))
        total_loss = 0.0
        for i in range(0, len(X_train), BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            xb = X_train[idx].to(device)
            yb = y_train_t[idx].to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val.to(device)).argmax(dim=-1).cpu().numpy()
        val_f1 = evaluate_macro_f1(y_val, val_preds)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | loss: {total_loss/(len(X_train)//BATCH_SIZE+1):.4f} | val_f1: {val_f1:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test.to(device)).argmax(dim=-1).cpu().numpy()

    training_minutes = (time.time() - t0) / 60
    macro_f1 = evaluate_macro_f1(y_test, test_preds)
    accuracy  = evaluate_accuracy(y_test, test_preds)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return macro_f1, accuracy, training_minutes, n_trainable


# ---------------------------------------------------------------------------
# Method: HVG + Harmony batch correction + MLP
# ---------------------------------------------------------------------------

def run_harmony_mlp():
    """
    Harmony PCA batch correction on HVG features, then MLP classifier.
    Harmony is the de-facto scRNA-seq batch correction standard.
    """
    import harmonypy as hm

    X_train_np = get_hvg_features(train_adata)
    X_val_np   = get_hvg_features(val_adata)
    X_test_np  = get_hvg_features(test_adata)

    # Harmony operates on PCA-reduced features (standard: 50 PCs)
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_np)
    X_val_scaled   = scaler.transform(X_val_np)
    X_test_scaled  = scaler.transform(X_test_np)
    # Clip extreme values to avoid overflow
    X_train_scaled = np.clip(X_train_scaled, -10, 10)
    X_val_scaled   = np.clip(X_val_scaled,   -10, 10)
    X_test_scaled  = np.clip(X_test_scaled,  -10, 10)
    pca = PCA(n_components=50, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca   = pca.transform(X_val_scaled)
    X_test_pca  = pca.transform(X_test_scaled)

    # Combine all splits for Harmony (it corrects all data together)
    import pandas as pd
    n_tr, n_va, n_te = len(X_train_pca), len(X_val_pca), len(X_test_pca)
    X_all = np.vstack([X_train_pca, X_val_pca, X_test_pca])
    batch_all = np.concatenate([
        train_adata.obs["batch"].values,
        val_adata.obs["batch"].values,
        test_adata.obs["batch"].values,
    ])
    meta = pd.DataFrame({"batch": batch_all})

    print("Running Harmony batch correction...")
    t0 = time.time()
    ho = hm.run_harmony(X_all, meta, "batch", max_iter_harmony=20, random_state=42)
    # harmonypy 0.2: Z_corr shape is (n_cells, n_features) — no transpose needed
    Zc = ho.Z_corr
    if Zc.shape[0] < Zc.shape[1]:  # (n_features, n_cells) → transpose
        Zc = Zc.T
    X_corrected = np.nan_to_num(Zc, nan=0.0)  # (n_cells, 50)
    print(f"Harmony done in {(time.time()-t0)/60:.1f} min")
    print(f"Corrected shape: {X_corrected.shape}, NaN: {np.isnan(X_corrected).sum()}")

    X_train_corr = torch.tensor(X_corrected[:n_tr].astype(np.float32))
    X_val_corr   = torch.tensor(X_corrected[n_tr:n_tr+n_va].astype(np.float32))
    X_test_corr  = torch.tensor(X_corrected[n_tr+n_va:].astype(np.float32))
    print(f"Train: {X_train_corr.shape}, Val: {X_val_corr.shape}, Test: {X_test_corr.shape}")

    input_dim = X_train_corr.shape[1]  # 50 PCs
    HARMONY_EPOCHS = 100
    model = MLP(input_dim, hidden_dim=256, n_classes=n_classes, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=HARMONY_EPOCHS)

    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)

    best_val_f1, best_state = 0.0, None

    for epoch in range(HARMONY_EPOCHS):
        if time.time() - t0 > time_budget_seconds:
            print(f"Time budget reached at epoch {epoch}")
            break

        model.train()
        perm = torch.randperm(len(X_train_corr))
        total_loss = 0.0
        for i in range(0, len(X_train_corr), BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            xb = X_train_corr[idx].to(device)
            yb = y_train_t[idx].to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_corr.to(device)).argmax(dim=-1).cpu().numpy()
        val_f1 = evaluate_macro_f1(y_val, val_preds)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | loss: {total_loss/(len(X_train_corr)//BATCH_SIZE+1):.4f} | val_f1: {val_f1:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_corr.to(device)).argmax(dim=-1).cpu().numpy()

    training_minutes = (time.time() - t0) / 60
    macro_f1 = evaluate_macro_f1(y_test, test_preds)
    accuracy  = evaluate_accuracy(y_test, test_preds)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Best val F1: {best_val_f1:.4f}")
    return macro_f1, accuracy, training_minutes, n_trainable


# ---------------------------------------------------------------------------
# Method: HVG + DANN (Domain-Adversarial Neural Network)
# Novel contribution: adversarial batch-effect removal for scRNA-seq
# ---------------------------------------------------------------------------

class GradientReversal(torch.autograd.Function):
    """Gradient reversal layer: forward=identity, backward=negate × lambda."""
    @staticmethod
    def forward(ctx, x, lam):
        ctx.save_for_backward(torch.tensor(lam))
        return x

    @staticmethod
    def backward(ctx, grad_output):
        lam, = ctx.saved_tensors
        return -lam * grad_output, None


class DANN(nn.Module):
    """
    Class-Conditional Domain-Adversarial Neural Network for scRNA-seq.
    Shared encoder → cell type classifier + class-conditioned batch discriminator.
    The batch discriminator is conditioned on the cell type label, ensuring we only
    remove batch effects *within* the same cell type — preserving class-discriminative signal.
    """
    def __init__(self, input_dim, hidden_dim, n_classes, n_batches, dropout=0.2):
        super().__init__()
        enc_dim = hidden_dim // 2
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, enc_dim),
            nn.BatchNorm1d(enc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cell_type_head = nn.Linear(enc_dim, n_classes)
        # Batch discriminator takes (z ‖ cell_type_one_hot) — class-conditional
        self.batch_head = nn.Sequential(
            nn.Linear(enc_dim + n_classes, enc_dim // 2),
            nn.ReLU(),
            nn.Linear(enc_dim // 2, n_batches),
        )
        self.n_classes = n_classes

    def forward(self, x, y_onehot, lam=1.0):
        z = self.encoder(x)
        cell_logits = self.cell_type_head(z)
        # Condition batch discriminator on cell type (detached — no CT gradient)
        z_rev = GradientReversal.apply(z, lam)
        batch_input = torch.cat([z_rev, y_onehot], dim=-1)
        batch_logits = self.batch_head(batch_input)
        return cell_logits, batch_logits

    def encode(self, x):
        return self.encoder(x)


def run_dann():
    """
    HVG + DANN: adversarially removes batch effects while classifying cell types.
    Novel method: gradient-reversal adversarial training on scRNA-seq batch labels.
    """
    from sklearn.preprocessing import LabelEncoder as LE

    X_train, X_val, X_test = get_hvg_tensors()
    input_dim = X_train.shape[1]

    # Encode batch labels
    batch_encoder = LE()
    b_train = batch_encoder.fit_transform(train_adata.obs["batch"])
    b_val   = batch_encoder.transform(val_adata.obs["batch"])
    n_batches = len(batch_encoder.classes_)
    print(f"Batches: {n_batches}, Cell types: {n_classes}")

    b_train_t = torch.tensor(b_train, dtype=torch.long)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)

    DANN_EPOCHS = 200  # more epochs to let class-conditional adversarial converge
    model = DANN(input_dim, hidden_dim=512, n_classes=n_classes,
                 n_batches=n_batches, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    ct_criterion    = nn.CrossEntropyLoss()
    batch_criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DANN_EPOCHS)

    def to_onehot(labels, n_classes):
        oh = torch.zeros(len(labels), n_classes)
        oh[torch.arange(len(labels)), labels] = 1.0
        return oh

    best_val_f1, best_state = 0.0, None
    t0 = time.time()

    for epoch in range(DANN_EPOCHS):
        if time.time() - t0 > time_budget_seconds:
            print(f"Time budget reached at epoch {epoch}")
            break

        # Anneal lambda: ramp from 0 → 0.5 (cap prevents overconfident adversarial)
        p = epoch / DANN_EPOCHS
        lam = min(0.5, 2.0 / (1.0 + np.exp(-10 * p)) - 1.0)

        model.train()
        perm = torch.randperm(len(X_train))
        total_ct_loss = total_batch_loss = 0.0
        n_batches_step = max(1, len(X_train) // BATCH_SIZE)

        for i in range(0, len(X_train), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb  = X_train[idx].to(device)
            yb  = y_train_t[idx].to(device)
            bb  = b_train_t[idx].to(device)
            # Condition batch discriminator on true cell type labels (one-hot)
            yb_oh = to_onehot(y_train_t[idx], n_classes).to(device)

            optimizer.zero_grad()
            ct_logits, batch_logits = model(xb, yb_oh, lam=lam)
            ct_loss    = ct_criterion(ct_logits, yb)
            batch_loss = batch_criterion(batch_logits, bb)
            loss = ct_loss + 0.3 * batch_loss
            loss.backward()
            optimizer.step()
            total_ct_loss    += ct_loss.item()
            total_batch_loss += batch_loss.item()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            # At test time: use predicted class for conditioning
            val_x = X_val.to(device)
            ct_logits_v, _ = model(val_x,
                                   to_onehot(torch.zeros(len(val_x), dtype=torch.long),
                                             n_classes).to(device), lam=0.0)
            # Re-run with predicted labels (self-conditioning)
            pred_labels = ct_logits_v.argmax(dim=-1).cpu()
            yv_oh = to_onehot(pred_labels, n_classes).to(device)
            val_ct_logits, _ = model(val_x, yv_oh, lam=0.0)
            val_preds = val_ct_logits.argmax(dim=-1).cpu().numpy()
        val_f1 = evaluate_macro_f1(y_val, val_preds)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | ct_loss: {total_ct_loss/n_batches_step:.4f} | "
                  f"batch_loss: {total_batch_loss/n_batches_step:.4f} | "
                  f"val_f1: {val_f1:.4f} | lam: {lam:.3f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_x = X_test.to(device)
        # Self-conditioning: first pass to get predictions, second pass with predicted labels
        ct_logits_t, _ = model(test_x,
                               to_onehot(torch.zeros(len(test_x), dtype=torch.long),
                                         n_classes).to(device), lam=0.0)
        pred_labels = ct_logits_t.argmax(dim=-1).cpu()
        yt_oh = to_onehot(pred_labels, n_classes).to(device)
        test_ct_logits, _ = model(test_x, yt_oh, lam=0.0)
        test_preds = test_ct_logits.argmax(dim=-1).cpu().numpy()

    training_minutes = (time.time() - t0) / 60
    macro_f1 = evaluate_macro_f1(y_test, test_preds)
    accuracy  = evaluate_accuracy(y_test, test_preds)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Best val F1: {best_val_f1:.4f}")
    return macro_f1, accuracy, training_minutes, n_trainable


# ---------------------------------------------------------------------------
# Method: Geneformer V2-104M linear probe
# ---------------------------------------------------------------------------

def _load_raw_splits():
    """
    Load raw-count AnnData and return splits aligned with train/val/test indices.
    Uses the same cell filtering as load_pancreas_splits().
    """
    import scanpy as sc_
    from sklearn.model_selection import train_test_split as tts
    from prepare import RANDOM_SEED, TEST_FRACTION, VAL_FRACTION, DATA_DIR as _DATA_DIR

    raw_path = _DATA_DIR / "pancreas_raw.h5ad"
    adata_raw = sc_.read_h5ad(raw_path)

    # Mirror the rare-type filter from load_pancreas_splits
    from prepare import CELL_TYPE_COL as _CTCOL
    ct_counts = adata_raw.obs[_CTCOL].value_counts()
    valid_cts = ct_counts[ct_counts >= 5].index
    adata_raw = adata_raw[adata_raw.obs[_CTCOL].isin(valid_cts)].copy()

    labels = adata_raw.obs[_CTCOL].values
    idx = np.arange(len(adata_raw))
    idx_trainval, idx_test = tts(idx, test_size=TEST_FRACTION, stratify=labels, random_state=RANDOM_SEED)
    labels_tv = labels[idx_trainval]
    idx_train, idx_val = tts(idx_trainval, test_size=VAL_FRACTION / (1 - TEST_FRACTION),
                             stratify=labels_tv, random_state=RANDOM_SEED)
    return adata_raw[idx_train], adata_raw[idx_val], adata_raw[idx_test]


def _geneformer_tokenize(adata_raw, token_dict, gene_median_dict,
                          cls_id=2, eos_id=3, max_len=2048, target_sum=1e4):
    """
    Proper Geneformer tokenization: normalize raw counts by cell total and gene median,
    rank genes by normalized expression, return token ID sequences.
    """
    gene_ids = np.array(adata_raw.var_names)  # Ensembl IDs
    valid_mask = np.array([g in token_dict and g in gene_median_dict for g in gene_ids])
    valid_idx = np.where(valid_mask)[0]
    valid_tokens = np.array([token_dict[gene_ids[i]] for i in valid_idx])
    valid_medians = np.array([gene_median_dict[gene_ids[i]] for i in valid_idx])

    X = adata_raw[:, valid_idx].X
    if sp.issparse(X):
        X = X.toarray()

    n_counts = adata_raw.obs["n_counts"].values  # total raw counts per cell

    sequences = []
    for i in range(X.shape[0]):
        raw_expr = X[i]
        nc = max(n_counts[i], 1.0)
        nonzero = np.where(raw_expr > 0)[0]
        if len(nonzero) == 0:
            sequences.append(np.array([cls_id, eos_id], dtype=np.int64))
            continue
        norm_expr = raw_expr[nonzero] / nc * target_sum / valid_medians[nonzero]
        toks = valid_tokens[nonzero]
        order = np.argsort(-norm_expr)
        genes = toks[order[:max_len - 2]]
        seq = np.concatenate([[cls_id], genes, [eos_id]])
        sequences.append(seq.astype(np.int64))
    return sequences


def _geneformer_embed(sequences, model, pad_id=0, batch_size=64, max_len=2048):
    """
    Forward pass sequences through Geneformer, extract [CLS] (position 0) embeddings.
    """
    model.eval()
    embeddings = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i + batch_size]
        lengths = [len(s) for s in batch]
        L = min(max(lengths), max_len)
        input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), L), dtype=torch.long)
        for j, seq in enumerate(batch):
            n = min(len(seq), L)
            input_ids[j, :n] = torch.tensor(seq[:n])
            attention_mask[j, :n] = 1

        with torch.no_grad():
            out = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
            )
        cls_emb = out.last_hidden_state[:, 0, :].cpu().float().numpy()
        embeddings.append(cls_emb)
        if (i // batch_size) % 10 == 0:
            print(f"  Embedded {i + len(batch)}/{len(sequences)} cells")
    return np.vstack(embeddings)


def _load_geneformer_dicts():
    """Load Geneformer token and gene median dictionaries."""
    import pickle
    from pathlib import Path
    gf_pkg = Path(__file__).parent / ".venv/lib/python3.10/site-packages/geneformer"
    with open(gf_pkg / "token_dictionary_gc104M.pkl", "rb") as f:
        token_dict = pickle.load(f)
    with open(gf_pkg / "gene_median_dictionary_gc104M.pkl", "rb") as f:
        gene_median_dict = pickle.load(f)
    return token_dict, gene_median_dict


def run_geneformer_linear_probe():
    """
    Geneformer V2-104M: freeze backbone, extract [CLS] embeddings, train logistic regression.
    Uses proper raw-count tokenization.
    """
    from transformers import BertModel, BertConfig

    model_dir = MODEL_DIR / "Geneformer-V2-104M"
    print("Loading token/median dictionaries...")
    token_dict, gene_median_dict = _load_geneformer_dicts()
    print(f"Token dict: {len(token_dict)} entries")

    print("Loading raw-count splits for proper tokenization...")
    raw_train, raw_val, raw_test = _load_raw_splits()

    print("Loading Geneformer V2-104M...")
    config = BertConfig.from_pretrained(str(model_dir))
    gf_model = BertModel.from_pretrained(str(model_dir), config=config).to(device)
    gf_model.eval()
    n_params = sum(p.numel() for p in gf_model.parameters())
    print(f"Model: {n_params:,} params")

    SEQ_LEN = 256
    print(f"Tokenizing cells (seq_len={SEQ_LEN})...")
    t0 = time.time()
    train_seqs = _geneformer_tokenize(raw_train, token_dict, gene_median_dict, max_len=SEQ_LEN)
    val_seqs   = _geneformer_tokenize(raw_val,   token_dict, gene_median_dict, max_len=SEQ_LEN)
    test_seqs  = _geneformer_tokenize(raw_test,  token_dict, gene_median_dict, max_len=SEQ_LEN)
    seq_lens = [len(s) for s in train_seqs]
    print(f"Seq len: mean={np.mean(seq_lens):.0f}, max={np.max(seq_lens)}")

    print("Extracting train embeddings...")
    X_train_emb = _geneformer_embed(train_seqs, gf_model, batch_size=32, max_len=SEQ_LEN)
    print("Extracting val embeddings...")
    X_val_emb   = _geneformer_embed(val_seqs,   gf_model, batch_size=32, max_len=SEQ_LEN)
    print("Extracting test embeddings...")
    X_test_emb  = _geneformer_embed(test_seqs,  gf_model, batch_size=32, max_len=SEQ_LEN)
    print(f"Embedding shape: {X_train_emb.shape}")
    embed_time = (time.time() - t0) / 60
    print(f"Embedding time: {embed_time:.1f} min")

    print("Training logistic regression on [CLS] embeddings...")
    remaining_sec = time_budget_seconds - (time.time() - t0)
    lr_iter = min(LR_MAX_ITER, max(100, int(remaining_sec / 2)))  # cap to remaining budget
    print(f"  LR max_iter={lr_iter} ({remaining_sec/60:.1f} min remaining)")
    clf = LogisticRegression(
        max_iter=lr_iter,
        C=1.0,
        solver="saga",
        multi_class="multinomial",
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )
    clf.fit(X_train_emb, y_train)
    training_minutes = (time.time() - t0) / 60

    val_preds  = clf.predict(X_val_emb)
    test_preds = clf.predict(X_test_emb)
    val_f1  = evaluate_macro_f1(y_val, val_preds)
    macro_f1 = evaluate_macro_f1(y_test, test_preds)
    accuracy = evaluate_accuracy(y_test, test_preds)
    print(f"Val macro F1: {val_f1:.4f}")

    n_trainable = clf.coef_.size + clf.intercept_.size
    return macro_f1, accuracy, training_minutes, n_trainable


# ---------------------------------------------------------------------------
# Method: Geneformer V2-104M LoRA fine-tuning
# ---------------------------------------------------------------------------

class GeneformerClassifier(nn.Module):
    """BERT backbone (with LoRA) + classification head."""
    def __init__(self, bert_model, hidden_size, n_classes):
        super().__init__()
        self.bert = bert_model
        self.classifier = nn.Linear(hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = out.last_hidden_state[:, 0, :]
        return self.classifier(cls_emb)


def run_geneformer_lora():
    """
    Geneformer V2-104M + LoRA: fine-tune low-rank adapters + classification head.
    Uses proper raw-count tokenization.
    """
    from transformers import BertModel, BertConfig
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset, DataLoader

    model_dir = MODEL_DIR / "Geneformer-V2-104M"
    print("Loading token/median dictionaries...")
    token_dict, gene_median_dict = _load_geneformer_dicts()

    print("Loading raw-count splits...")
    raw_train, raw_val, raw_test = _load_raw_splits()

    SEQ_LEN = 512
    print(f"Tokenizing cells (seq_len={SEQ_LEN})...")
    train_seqs = _geneformer_tokenize(raw_train, token_dict, gene_median_dict, max_len=SEQ_LEN)
    val_seqs   = _geneformer_tokenize(raw_val,   token_dict, gene_median_dict, max_len=SEQ_LEN)
    test_seqs  = _geneformer_tokenize(raw_test,  token_dict, gene_median_dict, max_len=SEQ_LEN)

    # Pad sequences into tensors
    def pad_sequences(seqs, pad_id=0, max_len=SEQ_LEN):  # noqa: E306
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        masks = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            n = min(len(seq), max_len)
            input_ids[i, :n] = torch.tensor(seq[:n])
            masks[i, :n] = 1
        return input_ids, masks

    train_ids, train_masks = pad_sequences(train_seqs)
    val_ids,   val_masks   = pad_sequences(val_seqs)
    test_ids,  test_masks  = pad_sequences(test_seqs)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)

    class CellDataset(Dataset):
        def __init__(self, ids, masks, labels):
            self.ids, self.masks, self.labels = ids, masks, labels
        def __len__(self): return len(self.labels)
        def __getitem__(self, i):
            return self.ids[i], self.masks[i], self.labels[i]

    LORA_TRAIN_BS = 16  # training needs activations (3-4x inference memory); 16 safer
    train_loader = DataLoader(CellDataset(train_ids, train_masks, y_train_t),
                              batch_size=LORA_TRAIN_BS, shuffle=True, drop_last=False)
    val_loader   = DataLoader(CellDataset(val_ids,   val_masks,   torch.tensor(y_val,  dtype=torch.long)),
                              batch_size=LORA_TRAIN_BS * 2, shuffle=False)

    print("Loading Geneformer V2-104M...")
    config = BertConfig.from_pretrained(str(model_dir))
    bert = BertModel.from_pretrained(str(model_dir), config=config)

    lora_cfg = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["query", "key", "value", "dense"],
        bias="none",
    )
    bert = get_peft_model(bert, lora_cfg)
    bert.print_trainable_parameters()

    model = GeneformerClassifier(bert, config.hidden_size, n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    best_val_f1, best_state = 0.0, None
    t0 = time.time()
    epoch = 0

    while time.time() - t0 < time_budget_seconds:
        model.train()
        total_loss = 0.0
        for ids_b, masks_b, labels_b in train_loader:
            if time.time() - t0 > time_budget_seconds:
                break
            ids_b    = ids_b.to(device)
            masks_b  = masks_b.to(device)
            labels_b = labels_b.to(device)
            optimizer.zero_grad()
            logits = model(ids_b, masks_b)
            loss = criterion(logits, labels_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        all_preds = []
        with torch.no_grad():
            for ids_b, masks_b, _ in val_loader:
                logits = model(ids_b.to(device), masks_b.to(device))
                all_preds.append(logits.argmax(dim=-1).cpu().numpy())
        val_preds = np.concatenate(all_preds)
        val_f1 = evaluate_macro_f1(y_val, val_preds)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        epoch += 1
        elapsed = (time.time() - t0) / 60
        print(f"Epoch {epoch:3d} | loss: {total_loss/len(train_loader):.4f} | val_f1: {val_f1:.4f} | {elapsed:.1f}min")

    print(f"Best val F1: {best_val_f1:.4f} after {epoch} epochs")
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(test_ids), LORA_TRAIN_BS * 2):
            ids_b   = test_ids[i:i+LORA_TRAIN_BS*2].to(device)
            masks_b = test_masks[i:i+LORA_TRAIN_BS*2].to(device)
            all_preds.append(model(ids_b, masks_b).argmax(dim=-1).cpu().numpy())
    test_preds = np.concatenate(all_preds)

    training_minutes = (time.time() - t0) / 60
    macro_f1 = evaluate_macro_f1(y_test, test_preds)
    accuracy  = evaluate_accuracy(y_test, test_preds)
    return macro_f1, accuracy, training_minutes, n_trainable


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

RUNNERS = {
    ("hvg_baseline",       "logistic_regression"): run_logistic_regression,
    ("hvg_baseline",       "mlp"):                 run_mlp,
    ("hvg_baseline",       "dann"):                run_dann,
    ("hvg_baseline",       "harmony_mlp"):         run_harmony_mlp,
    ("geneformer_v2_104m", "linear_probe"):        run_geneformer_linear_probe,
    ("geneformer_v2_104m", "lora"):                run_geneformer_lora,
}

key = (MODEL_NAME, METHOD_NAME)
if key not in RUNNERS:
    raise ValueError(f"Unknown (model, method) combination: {key}. Available: {list(RUNNERS)}")

print(f"\nModel:  {MODEL_NAME}")
print(f"Method: {METHOD_NAME}")
print(f"Budget: {TIME_BUDGET_MINUTES} minutes\n")

macro_f1, accuracy, training_minutes, n_trainable = RUNNERS[key]()

print_results(macro_f1, accuracy, training_minutes, MODEL_NAME, METHOD_NAME, n_trainable)
