# domain-adaptation

Autonomous domain adaptation experiments for scRNA-seq foundation models on Apple Silicon.

## Overview

Compares and develops domain adaptation methods for three scRNA-seq foundation models:

| Model | Architecture | Params | Pre-training cells |
|-------|-------------|--------|-------------------|
| **Geneformer V2-104M** | BERT encoder | 104M | 104M human cells |
| **scGPT** | GPT decoder | 51M | 33M human cells |
| **scFoundation** | Asymmetric enc-dec | 100M | 50M+ human cells |

**Task:** Cell type classification on the Pancreas multi-batch benchmark (5 sequencing protocols, ~14K cells, 13 cell types).

**Metric:** Macro F1 (higher is better).

**Methods compared:** Linear probing → LoRA → Full fine-tuning → Gene Encoder Prompt → novel method.

## Quick Start

```bash
uv sync
uv run prepare.py   # one-time: download data and model weights
uv run adapt.py     # run current experiment
```

## Results

See `results.tsv` for all experiments.

## Branch

Active research: `domain-adaptation/apr6`
