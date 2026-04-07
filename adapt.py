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
METHOD_NAME = "linear_probe"          # "logistic_regression" | "mlp" | "linear_probe" | "lora" | "full_finetune" | "gene_encoder_prompt"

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
# Method: Geneformer V2-104M linear probe
# ---------------------------------------------------------------------------

def _geneformer_tokenize(adata, token_dict, pad_id=0, cls_id=2, eos_id=3,
                          max_len=2048, batch_size=512):
    """
    Rank genes by log-normalized expression per cell → Geneformer token sequences.
    Returns list of token ID arrays (variable length, up to max_len genes + CLS/EOS).
    Works with log-normalized h5ad (no raw counts needed).
    """
    gene_ids = np.array(adata.var_names)
    valid_idx = np.where([g in token_dict for g in gene_ids])[0]
    valid_tokens = np.array([token_dict[gene_ids[i]] for i in valid_idx])

    X = adata[:, valid_idx].X
    if sp.issparse(X):
        X = X.toarray()

    sequences = []
    for i in range(X.shape[0]):
        expr = X[i]
        nonzero = np.where(expr > 0)[0]
        if len(nonzero) == 0:
            sequences.append(np.array([cls_id, eos_id], dtype=np.int64))
            continue
        order = nonzero[np.argsort(-expr[nonzero])]
        genes = valid_tokens[order[:max_len - 2]]  # reserve CLS + EOS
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


def run_geneformer_linear_probe():
    """
    Geneformer V2-104M: freeze backbone, extract [CLS] embeddings, train logistic regression.
    """
    import pickle
    from transformers import BertModel, BertConfig
    from pathlib import Path

    model_dir = MODEL_DIR / "Geneformer-V2-104M"
    tok_dict_path = (Path(__file__).parent / ".venv/lib/python3.10/site-packages/geneformer"
                     / "token_dictionary_gc104M.pkl")

    print("Loading token dictionary...")
    with open(tok_dict_path, "rb") as f:
        token_dict = pickle.load(f)
    print(f"Token dict: {len(token_dict)} entries")

    print("Loading Geneformer V2-104M...")
    config = BertConfig.from_pretrained(str(model_dir))
    gf_model = BertModel.from_pretrained(str(model_dir), config=config).to(device)
    gf_model.eval()
    n_params = sum(p.numel() for p in gf_model.parameters())
    print(f"Model: {n_params:,} params")

    print("Tokenizing train cells...")
    t0 = time.time()
    train_seqs = _geneformer_tokenize(train_adata, token_dict, max_len=512)
    val_seqs   = _geneformer_tokenize(val_adata,   token_dict, max_len=512)
    test_seqs  = _geneformer_tokenize(test_adata,  token_dict, max_len=512)
    seq_lens = [len(s) for s in train_seqs]
    print(f"Seq len: mean={np.mean(seq_lens):.0f}, max={np.max(seq_lens)}")

    print("Extracting train embeddings...")
    X_train_emb = _geneformer_embed(train_seqs, gf_model, batch_size=16, max_len=512)
    print("Extracting val embeddings...")
    X_val_emb   = _geneformer_embed(val_seqs,   gf_model, batch_size=16, max_len=512)
    print("Extracting test embeddings...")
    X_test_emb  = _geneformer_embed(test_seqs,  gf_model, batch_size=16, max_len=512)
    print(f"Embedding shape: {X_train_emb.shape}")
    embed_time = (time.time() - t0) / 60
    print(f"Embedding time: {embed_time:.1f} min")

    print("Training logistic regression on [CLS] embeddings...")
    clf = LogisticRegression(
        max_iter=LR_MAX_ITER,
        C=1.0,
        solver="saga",
        multi_class="multinomial",
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )
    t1 = time.time()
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
# Dispatch
# ---------------------------------------------------------------------------

RUNNERS = {
    ("hvg_baseline",       "logistic_regression"): run_logistic_regression,
    ("hvg_baseline",       "mlp"):                 run_mlp,
    ("geneformer_v2_104m", "linear_probe"):        run_geneformer_linear_probe,
    ("geneformer_v2_104m", "lora"):                lambda: (_ for _ in ()).throw(NotImplementedError("Exp04")),
}

key = (MODEL_NAME, METHOD_NAME)
if key not in RUNNERS:
    raise ValueError(f"Unknown (model, method) combination: {key}. Available: {list(RUNNERS)}")

print(f"\nModel:  {MODEL_NAME}")
print(f"Method: {METHOD_NAME}")
print(f"Budget: {TIME_BUDGET_MINUTES} minutes\n")

macro_f1, accuracy, training_minutes, n_trainable = RUNNERS[key]()

print_results(macro_f1, accuracy, training_minutes, MODEL_NAME, METHOD_NAME, n_trainable)
