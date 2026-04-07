# domain-adaptation

Autonomous domain adaptation research for scRNA-seq foundation models.

## Goal

Compare and develop domain adaptation methods for single-cell RNA sequencing (scRNA-seq) foundation models. The primary task is **cell type classification** on the Pancreas multi-batch benchmark (5 sequencing protocols, ~14K cells, 13 cell types).

**Metric:** Macro F1 (higher is better). This is the ground truth metric — do not modify `prepare.py`.

## Models Under Study

Three foundation models, each representing a different architecture family:

1. **scGPT** (`scgpt` package, `whole_human` checkpoint) — GPT-style generative transformer, 51M params, pre-trained on 33M human cells
2. **Geneformer V2-104M** (`geneformer` package, `ctheodoris/Geneformer` HuggingFace) — BERT-style encoder, 104M params, pre-trained on 104M human cells
3. **scFoundation** (`modelgenerator` package, `genbio-ai/scFoundation` HuggingFace) — Asymmetric encoder-decoder, 100M params, pre-trained on 50M+ human cells

Model weights are cached in `~/.cache/domain-adaptation/`.

## Domain Adaptation Methods

The methods to compare (implemented in `adapt.py`):

- **`linear_probe`** — Freeze backbone, train classification head only
- **`lora`** — LoRA adapters on attention matrices (peft library)
- **`full_finetune`** — All weights unfrozen, train end-to-end
- **`gene_encoder_prompt`** — scRNA-seq-specific adapter (best published PEFT for this domain)
- **novel** — Your proposed new method (developed iteratively)

## Setup (one-time)

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr6`). Branch `domain-adaptation/<tag>` must not already exist.
2. **Create branch**: `git checkout -b domain-adaptation/<tag>` from master.
3. **Read these files**: `program.md`, `prepare.py`, `adapt.py`.
4. **Verify data**: Check `~/.cache/domain-adaptation/` for the Pancreas dataset and model checkpoints. If missing, run `uv run prepare.py`.
5. **Initialize results.tsv**: Create with header row only. Baseline recorded after first run.

## Experimentation

Each experiment:
- Runs for a **fixed time budget of 30 minutes** (wall clock training time, excluding startup)
- Tests one model × one adaptation method (or a variation thereof)
- Is launched with: `uv run adapt.py`

**What you CAN modify:** `adapt.py` — model choice, adaptation method, hyperparameters, architecture of adapter layers, loss functions, data augmentation.

**What you CANNOT modify:** `prepare.py` (evaluation, data loading, preprocessing pipeline).

**The goal:** Get the highest macro F1 on the held-out Pancreas test split, while keeping the method generalizable.

**Simplicity criterion:** As in autoresearch — a marginal gain from complex code is not worth it. A simplification that maintains performance is always worth keeping.

## Output Format

The script prints a summary:

```
---
macro_f1:         0.912
accuracy:         0.934
training_minutes: 30.0
model:            geneformer_v2_104m
method:           lora
n_trainable_params: 1_342_976
---
```

Record `macro_f1` as the primary metric in `results.tsv`.

## Results TSV Format

```
commit  macro_f1  model  method  description
```

## Experiment Strategy

Start with the baseline matrix:
1. **Exp01:** scGPT + linear_probe (baseline for scGPT)
2. **Exp02:** Geneformer + linear_probe (baseline for Geneformer)
3. **Exp03:** scFoundation + linear_probe (baseline for scFoundation)
4. **Exp04:** Best model + lora
5. **Exp05:** Best model + full_finetune
6. **Exp06:** Best model + gene_encoder_prompt
7. **Exp07+:** Develop and test novel method(s) on best model

The cross-model comparison reveals which foundation model has the best transferable representations. The method comparison reveals the best adaptation strategy. Together they inform a novel combined approach.
