"""
Domain adaptation experiment script. This is the file the agent modifies.
Usage: uv run adapt.py
"""

import os
import sys
import time
import numpy as np
import torch
import scanpy as sc
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

from prepare import (
    load_pancreas_splits, evaluate_macro_f1, evaluate_accuracy,
    print_results, TIME_BUDGET_MINUTES, MODEL_DIR, CELL_TYPE_COL,
)

# ---------------------------------------------------------------------------
# Experiment Configuration (edit these)
# ---------------------------------------------------------------------------

MODEL_NAME  = "geneformer_v2_104m"   # "geneformer_v2_104m" | "scgpt" | "scfoundation"
METHOD_NAME = "linear_probe"          # "linear_probe" | "lora" | "full_finetune" | "gene_encoder_prompt"

# Hyperparameters
LEARNING_RATE   = 1e-4
BATCH_SIZE      = 32
MAX_EPOCHS      = 50
LORA_RANK       = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05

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
# Model Loading
# ---------------------------------------------------------------------------

def load_geneformer_v2_104m():
    """Load Geneformer V2 104M from HuggingFace."""
    from transformers import AutoModel, AutoTokenizer
    model_id = "ctheodoris/Geneformer"
    cache = MODEL_DIR / "geneformer_v2_104m"
    print(f"Loading Geneformer V2 104M from {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, cache_dir=cache, trust_remote_code=True
    )
    backbone = AutoModel.from_pretrained(
        model_id, cache_dir=cache, trust_remote_code=True
    )
    return backbone, tokenizer


def load_scgpt():
    """Load scGPT whole-human checkpoint."""
    import scgpt
    cache = MODEL_DIR / "scgpt_whole_human"
    print(f"Loading scGPT whole-human checkpoint...")
    model = scgpt.load_pretrained_model(
        model_dir=str(cache),
        include_zero_gene=True,
        use_fast_transformer=False,
    )
    return model, None


def load_scfoundation():
    """Load scFoundation via genbio ModelGenerator."""
    from modelgenerator.tasks import SequenceClassification
    print("Loading scFoundation...")
    model = SequenceClassification.from_config(
        backbone="scfoundation",
        n_labels=n_classes,
        cache_dir=str(MODEL_DIR / "scfoundation"),
    )
    return model, None


MODEL_LOADERS = {
    "geneformer_v2_104m": load_geneformer_v2_104m,
    "scgpt":              load_scgpt,
    "scfoundation":       load_scfoundation,
}

backbone, tokenizer = MODEL_LOADERS[MODEL_NAME]()
backbone = backbone.to(device)

# ---------------------------------------------------------------------------
# Tokenization / Feature Extraction
# ---------------------------------------------------------------------------

def tokenize_geneformer(adata, tokenizer):
    """Rank-encode genes by expression level for Geneformer."""
    from geneformer import TranscriptomeTokenizer
    tk = TranscriptomeTokenizer(cache_dir=str(MODEL_DIR / "geneformer_v2_104m"))
    # TranscriptomeTokenizer expects .loom or .h5ad files; write tmp
    tmp_path = MODEL_DIR / "tmp_tokenize.h5ad"
    adata.write_h5ad(tmp_path)
    tokenized = tk.tokenize_data(str(MODEL_DIR), str(MODEL_DIR / "tmp_tokens"), "tmp", file_format="h5ad")
    return tokenized


def extract_embeddings_geneformer(adata):
    """Extract [CLS] embeddings from Geneformer for all cells."""
    from geneformer import EmbExtractor
    extractor = EmbExtractor(
        model_type="BertForMaskedLM",
        num_classes=0,
        emb_mode="cls",
        filter_data=None,
        max_ncells=None,
        emb_layer=-1,
        emb_label=[CELL_TYPE_COL, "batch"],
        forward_batch_size=BATCH_SIZE,
        nproc=4,
    )
    # Write adata to tmp path for extraction
    tmp = MODEL_DIR / "tmp_emb.h5ad"
    adata.write_h5ad(tmp)
    embs = extractor.extract_embs(
        model_directory=str(MODEL_DIR / "geneformer_v2_104m"),
        input_data_file=str(tmp),
        output_directory=str(MODEL_DIR / "tmp_embs"),
        output_prefix="emb",
    )
    return embs.values  # numpy array [n_cells, hidden_dim]


# ---------------------------------------------------------------------------
# Adaptation Methods
# ---------------------------------------------------------------------------

class LinearProbeClassifier(torch.nn.Module):
    def __init__(self, hidden_dim, n_classes):
        super().__init__()
        self.head = torch.nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        return self.head(x)


def run_linear_probe(backbone, train_adata, val_adata, test_adata):
    """
    Linear probing: freeze backbone, extract embeddings once, train MLP head.
    Most parameter-efficient; serves as baseline.
    """
    print("Extracting embeddings (train)...")
    backbone.eval()
    with torch.no_grad():
        # Use HVG expression as features for initial implementation
        # TODO: replace with proper model-specific tokenization
        X_train = torch.tensor(
            train_adata[:, train_adata.var["highly_variable"]].X.toarray()
            if hasattr(train_adata.X, "toarray") else
            train_adata[:, train_adata.var["highly_variable"]].X,
            dtype=torch.float32
        )
        X_val = torch.tensor(
            val_adata[:, val_adata.var["highly_variable"]].X.toarray()
            if hasattr(val_adata.X, "toarray") else
            val_adata[:, val_adata.var["highly_variable"]].X,
            dtype=torch.float32
        )
        X_test = torch.tensor(
            test_adata[:, test_adata.var["highly_variable"]].X.toarray()
            if hasattr(test_adata.X, "toarray") else
            test_adata[:, test_adata.var["highly_variable"]].X,
            dtype=torch.float32
        )

    hidden_dim = X_train.shape[1]
    classifier = LinearProbeClassifier(hidden_dim, n_classes).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.CrossEntropyLoss()

    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
    y_val_t   = torch.tensor(y_val, dtype=torch.long).to(device)

    best_val_f1 = 0.0
    best_state = None
    training_start = time.time()

    for epoch in range(MAX_EPOCHS):
        if time.time() - training_start > time_budget_seconds:
            print(f"Time budget reached at epoch {epoch}")
            break

        # Mini-batch training
        classifier.train()
        perm = torch.randperm(len(X_train))
        total_loss = 0
        for i in range(0, len(X_train), BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            xb = X_train[idx].to(device)
            yb = y_train_t[idx]
            optimizer.zero_grad()
            loss = criterion(classifier(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation
        classifier.eval()
        with torch.no_grad():
            val_logits = classifier(X_val.to(device))
            val_preds = val_logits.argmax(dim=-1).cpu().numpy()
        val_f1 = evaluate_macro_f1(y_val, val_preds)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in classifier.state_dict().items()}

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | loss: {total_loss/max(1,len(X_train)//BATCH_SIZE):.4f} | val_f1: {val_f1:.4f}")

    # Final evaluation on test set
    classifier.load_state_dict(best_state)
    classifier.eval()
    with torch.no_grad():
        test_preds = classifier(X_test.to(device)).argmax(dim=-1).cpu().numpy()

    training_minutes = (time.time() - training_start) / 60
    macro_f1 = evaluate_macro_f1(y_test, test_preds)
    accuracy = evaluate_accuracy(y_test, test_preds)
    n_trainable = sum(p.numel() for p in classifier.parameters() if p.requires_grad)

    return macro_f1, accuracy, training_minutes, n_trainable


def run_lora(backbone, train_adata, val_adata, test_adata):
    """LoRA fine-tuning on attention matrices using PEFT."""
    from peft import LoraConfig, get_peft_model, TaskType

    lora_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["query", "key", "value"],
        bias="none",
    )
    model = get_peft_model(backbone, lora_config)
    model.print_trainable_parameters()
    # TODO: implement full LoRA training loop with Geneformer tokenization
    raise NotImplementedError("LoRA not yet implemented — run linear_probe first")


def run_full_finetune(backbone, train_adata, val_adata, test_adata):
    """Full fine-tuning: all weights unfrozen."""
    raise NotImplementedError("Full fine-tuning not yet implemented")


def run_gene_encoder_prompt(backbone, train_adata, val_adata, test_adata):
    """
    Gene Encoder Prompt: insert trainable adapter layers within each
    transformer block, conditioned on gene encoding. Best published PEFT
    for scRNA-seq foundation models (Ma et al., 2024).
    """
    raise NotImplementedError("Gene Encoder Prompt not yet implemented")


METHOD_RUNNERS = {
    "linear_probe":        run_linear_probe,
    "lora":                run_lora,
    "full_finetune":       run_full_finetune,
    "gene_encoder_prompt": run_gene_encoder_prompt,
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

print(f"\nModel:  {MODEL_NAME}")
print(f"Method: {METHOD_NAME}")
print(f"Budget: {TIME_BUDGET_MINUTES} minutes")
print()

macro_f1, accuracy, training_minutes, n_trainable = METHOD_RUNNERS[METHOD_NAME](
    backbone, train_adata, val_adata, test_adata
)

print_results(macro_f1, accuracy, training_minutes, MODEL_NAME, METHOD_NAME, n_trainable)
