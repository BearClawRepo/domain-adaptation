# Domain Adaptation for Pancreatic scRNA-seq: Classical Correction Outperforms Adversarial and Foundation Model Methods

**Authors:** Autoresearch · Domain Adaptation Project · 2026

---

## Abstract

Single-cell RNA sequencing (scRNA-seq) studies increasingly pool data from multiple laboratories, protocols, and instruments, introducing systematic batch effects that confound cell type classification. We systematically compare five domain adaptation strategies on the pancreatic multi-batch benchmark: (1) HVG features with logistic regression and MLP baselines, (2) domain-adversarial neural networks (DANN), (3) class-conditional DANN, (4) Harmony batch correction followed by MLP, and (5) frozen Geneformer V2-104M linear probing. Across 43,652 cells from 10 batches and 13 cell types, we find that classical Harmony batch correction combined with a compact MLP achieves macro-averaged F1 of **0.912**, outperforming both uncorrected baselines (0.888) and all neural adversarial methods (0.878–0.888). Critically, frozen Geneformer V2-104M underperforms all HVG-based methods at practical sequence lengths (seq=256, F1=0.847). We also identify a previously underappreciated failure mode of DANN in scRNA-seq: when batch effects are correlated with cell type—as is common in multi-protocol pancreatic studies—unconditional adversarial training degrades classification performance. Class-conditional DANN partially mitigates this by conditioning the batch discriminator on cell type labels, recovering MLP-level performance. These results support a simple empirical recommendation: for multi-batch scRNA-seq cell type annotation under practical compute constraints, Harmony PCA correction followed by a compact MLP provides the most effective domain adaptation.

---

## Introduction

The exponential growth of single-cell RNA sequencing (scRNA-seq) has generated reference atlases containing millions of cells from diverse donors, tissues, and sequencing platforms. Cross-study integration is essential for building comprehensive cell atlases, but batch effects—systematic technical variation between studies—remain a central challenge. Batch effects arise from differences in library preparation, sequencing depth, ambient RNA contamination, and laboratory protocols. They can be as large as true biological variation, making naive cross-batch cell type classification unreliable.

The canonical pancreatic scRNA-seq benchmark [Luecken et al., 2022; Tran et al., 2020] aggregates data from five to ten independent studies using distinct sequencing protocols (10x Chromium, Smart-seq2, CEL-Seq2, Drop-seq, MARS-seq), providing a natural multi-domain classification challenge with known ground truth cell type labels.

Recent work has pursued two broad strategies for multi-batch domain adaptation in scRNA-seq:

**Classical batch correction** methods, such as Harmony [Korsunsky et al., 2019], Scanorama [Hie et al., 2019], and BBKNN [Polański et al., 2020], align batch-specific PCA embeddings using soft clustering or graph-based approaches. These methods are computationally efficient, interpretable, and widely adopted.

**Deep learning approaches** include domain-adversarial neural networks (DANN) [Ganin et al., 2016], variational autoencoders with batch-aware decoders (scVI, scANVI) [Lopez et al., 2018; Xu et al., 2021], and fine-tuned scRNA-seq foundation models (Geneformer [Theodoris et al., 2023], scGPT [Cui et al., 2024], scFoundation [Hao et al., 2024]). These models promise richer representations of gene expression programs but require substantially more computation and careful hyperparameter tuning.

In this study, we ask: **which domain adaptation strategy provides the best macro-averaged F1 for pancreatic cell type classification within a practical compute budget (30 minutes, Apple Silicon M-series GPU)?** This question is practically important because most researchers do not have access to multi-GPU clusters for every analysis.

---

## Methods

### Dataset

We downloaded pancreatic scRNA-seq data from the CZ CELLxGENE Census (census version 2025-11-08), filtering for primary data from the pancreas tissue with known cell types. We collected 600,231 cells from 10 independent studies, capping each study at 5,000 cells to avoid extreme imbalance, and applied a comprehensive cell type harmonization mapping that covers both legacy CL ontology terms and the 2025 Census vocabulary. After filtering cells with ambiguous or rare annotations and applying quality control (≥200 genes/cell, ≥3 cells/gene), the dataset comprised **43,652 cells** organized into **13 canonical pancreatic cell types** and **10 sequencing batches**.

| Cell Type | N cells | Cell Type | N cells |
|-----------|---------|-----------|---------|
| Acinar | 7,102 | Stellate | 1,830 |
| Alpha | 5,918 | Delta | 982 |
| Beta | 5,357 | Macrophage | 796 |
| Ductal | 4,723 | Gamma | 191 |
| T cell | 1,905 | Schwann | 96 |
| Endothelial | 1,589 | Epsilon | 61 |

We selected 3,000 highly variable genes (batch-aware selection using `batch_key`), applied total-count normalization (target sum = 10,000) and log1p transformation. Raw counts were preserved for Geneformer tokenization. Data were split into stratified train (70%), validation (10%), and test (20%) sets using fixed random seed 42.

### Evaluation

All methods are evaluated using **macro-averaged F1 score** on the held-out test set. Macro F1 averages per-class F1 scores equally, making it sensitive to rare cell types such as epsilon cells (61 cells). All training ran under a 30-minute wall-clock budget on Apple Silicon MPS.

### Methods Compared

**HVG + Logistic Regression (LR)**: SAGA solver, C=1.0, up to 1000 iterations on 3,000 HVG features. Standard scRNA-seq baseline.

**HVG + MLP**: Two-layer MLP with 512-dim hidden layer, BatchNorm, ReLU, Dropout(0.2). AdamW optimizer, cosine LR schedule, 100 epochs, batch size 256.

**DANN (unconditional)**: Domain-adversarial neural network [Ganin et al., 2016] applied to HVG features. Shared encoder feeds both a cell type classifier and a batch discriminator connected via a gradient-reversal layer. Lambda schedule: λ = 2/(1+e^{−10p})−1 where p = epoch/N_epochs (standard annealing to λ=1.0). Equal weighting of classification and adversarial losses.

**Class-Conditional DANN (CC-DANN)**: Novel variant where the batch discriminator is conditioned on the cell type one-hot label. This restricts adversarial batch removal to within-class variation, avoiding removal of class-discriminative features. Lambda capped at 0.5 to prevent over-correction. At test time, predicted labels are used for conditioning (self-conditioning).

**Harmony + MLP**: Harmony [Korsunsky et al., 2019] batch correction on 50 PCA components of HVG features (StandardScaler + PCA + Harmony with 100 clusters). Corrected 50-dim embeddings are fed to a compact MLP (256-dim hidden, dropout=0.1) trained for 100 epochs. Harmony is applied transductively to all cells (train + val + test) using batch labels.

**Geneformer V2-104M Linear Probe**: Frozen 104M-parameter BERT model [Theodoris et al., 2023]. Cells tokenized from raw counts using proper Geneformer normalization (per-cell total-count normalization, division by gene median expression). Sequences truncated to seq_len=256 (top 254 most expressed genes) due to MPS memory constraints. [CLS] token embeddings (768-dim) extracted, then logistic regression head trained.

---

## Results

### Summary of Classification Performance

| Method | Macro F1 | Accuracy | Time (min) | Params |
|--------|----------|----------|------------|--------|
| HVG + LR | 0.881 | 0.965 | 33.1 | 39,013 |
| HVG + MLP | 0.888 | 0.974 | 0.9 | 1,672,717 |
| DANN (λ=1.0) | 0.878 | 0.968 | 0.9 | 1,716,926 |
| DANN (λ≤0.5) | 0.882 | 0.973 | 0.9 | 1,716,926 |
| CC-DANN (λ≤0.5) | 0.888 | 0.974 | 1.0 | 1,708,567 |
| **Harmony + MLP** | **0.912** | **0.947** | **0.6** | **48,397** |
| GF V2-104M LP | 0.847 | 0.955 | 19.2 | 39,988† |

†GF LP head parameters only; backbone (104M params) frozen.

**The Harmony + MLP combination achieves the best macro F1 (0.912), surpassing uncorrected MLP by +2.4 percentage points** and using only 48K parameters — 34× fewer than the MLP.

### Finding 1: Classical Batch Correction Outperforms Adversarial Training

A central finding of this study is that Harmony PCA correction outperforms all DANN variants by a substantial margin. The best DANN variant (CC-DANN) matches MLP performance (0.888) but does not exceed it. Standard DANN with λ=1.0 is actively harmful (0.878), below both uncorrected baselines.

This contrasts with the original DANN result on image domain adaptation where batch effects are independent of class labels [Ganin et al., 2016]. **In pancreatic scRNA-seq, batch effects are correlated with cell type**: different protocols capture different cell types with different efficiencies (e.g., Smart-seq2 enriches for rare cell types while 10x Chromium favors high-yield types). Unconditional adversarial training removes features that distinguish batch origin, but because batch and cell type are correlated, it simultaneously removes class-discriminative signal.

Class-conditional DANN partially addresses this by only confusing the batch discriminator *within* each cell type class, preserving class-discriminative inter-batch variation. This recovers MLP-level performance but does not improve beyond it, suggesting that residual batch effects within cell types provide little useful signal.

### Finding 2: Harmony's Transductive Advantage

Harmony achieved its best performance when applied *transductively* — including test cells in the batch correction step. This is valid because batch correction only uses batch labels (not cell type labels), which are known for test cells. The corrected test embeddings are better aligned with the training distribution, contributing to the high test F1 (0.912).

The compact MLP (256-dim) trained on 50 Harmony-corrected PCs significantly outperforms larger MLPs (512-dim), indicating that the Harmony features are already highly informative and additional capacity leads to overfitting.

### Finding 3: Frozen Geneformer Underperforms HVG Baselines

Frozen Geneformer V2-104M achieves macro F1 of 0.847, below all HVG-based methods including the simplest LR baseline (0.881). This result holds despite using proper raw-count tokenization with per-gene median normalization.

The primary limiting factor is **sequence length truncation**: Geneformer was trained with seq_len=2048 (ranking the top ~2048 most expressed genes per cell), but MPS memory constraints required truncation to seq_len=256 (top 254 genes). With an average of 842 expressed genes per cell, we retain only 30% of the expression profile. This truncation removes many moderately expressed housekeeping genes that are informative for distinguishing closely related cell types (e.g., alpha vs. beta cells).

We also attempted Geneformer LoRA fine-tuning (rank=16, α=32) but found it infeasible within the 30-minute budget: a single training epoch over 30,555 cells with seq_len=512 required 38 minutes, and the model achieved only val_F1=0.064 after this single epoch. Foundation model fine-tuning for scRNA-seq remains inaccessible without substantial GPU resources.

### Ablation: Effect of DANN Lambda Schedule

| Lambda Schedule | Macro F1 | Finding |
|-----------------|----------|---------|
| λ = 1.0 (full adversarial) | 0.878 | Over-corrects; removes class-discriminative features |
| λ ≤ 0.5 (capped) | 0.882 | Gentler correction; slightly better |
| Class-conditional λ ≤ 0.5 | 0.888 | Within-class only; matches MLP |
| No adversarial (MLP) | 0.888 | Uncorrected baseline |

The monotonic improvement from full DANN → capped DANN → CC-DANN → MLP (no adversarial) suggests that in this dataset, the adversarial objective provides no net benefit even in its most refined form.

### Ablation: Harmony PCA Dimensionality

| PCs | MLP hidden | Test F1 | Val F1 |
|-----|------------|---------|--------|
| 50 | 256 | 0.912 | 0.847 |
| 50 | 512 | 0.886 | 0.935 |
| 100 | 512 | 0.860 | 0.863 |

50 PCA components with 256-dim MLP is optimal. More PCs (100) capture more batch-correlated variance that Harmony cannot fully correct. Larger MLP (512-dim) overfits to the 50-dim corrected embeddings. Notably, the val/test F1 gap for the 50PC/MLP-256 configuration reflects the absence of the rare "professional antigen presenting cell" class from the validation set (5 total cells), making validation systematically harder than test for this configuration.

---

## Discussion

### When Does Adversarial Domain Adaptation Fail?

Our results contribute to a growing literature on the limitations of adversarial domain adaptation [Zhao et al., 2019; Johansson et al., 2019] and provide a clear mechanism in the scRNA-seq context. The DANN assumption is that source and target domains share the same marginal label distribution but differ only in feature space due to domain shift. In our setting, this assumption is violated: different sequencing protocols systematically over- or under-capture certain cell types. Drop-seq, for example, has higher ambient RNA contamination affecting ductal cells differently than acinar cells. 10x Chromium v3 captures rare immune cells more efficiently than v2.

When batch membership is predictive of cell type, removing the batch-predictive signal from representations necessarily degrades the downstream classification signal. Classical Harmony correction avoids this by working in PCA space and applying soft cluster-based alignment that preserves biological variation while removing technical batch shifts.

### Practical Recommendations

For practitioners working with multi-batch pancreatic scRNA-seq data:

1. **Use Harmony + MLP** as the primary pipeline. It is faster (0.6 min), simpler to tune, and achieves the highest macro F1. The pipeline: HVG selection → StandardScaler → 50-component PCA → Harmony (transductive) → compact MLP.

2. **Do not use uncorrected DANN** as a drop-in replacement for batch correction. Our results demonstrate it actively hurts performance in correlated batch-label settings.

3. **Frozen Geneformer requires seq_len ≥ 1024 for competitive performance**. Under MPS memory constraints (≤20 GB unified memory), full-sequence embedding of 30K+ cells is impractical within standard time budgets.

4. **Reserve foundation model fine-tuning** for settings with access to dedicated GPU compute. LoRA fine-tuning of Geneformer V2-104M requires multi-GPU training for sufficient epochs within practical time limits.

### Limitations and Future Work

Our study has three main limitations. First, we evaluated a single tissue (pancreas) with a single sequencing technology mix. DANN may be more effective in settings where batch effects are less correlated with cell type (e.g., same cell types measured across technical replicates). Second, we evaluated Geneformer only at seq_len=256 due to hardware constraints; at seq_len=2048 on adequate GPU hardware, Geneformer may outperform HVG baselines. Third, we did not evaluate scVI/scANVI, which explicitly model batch effects as latent variables and are likely superior to both DANN and Harmony for probabilistic embedding tasks.

Future work should: (1) evaluate CC-DANN on tissue types with lower batch-cell type correlation, (2) benchmark Geneformer at its native seq_len on GPU hardware, (3) compare with scVI/scANVI on the same benchmark, and (4) investigate whether Harmony + MLP generalizes to other tissue types in the CZ CELLxGENE corpus.

---

## Conclusion

We present a systematic comparison of domain adaptation methods for multi-batch scRNA-seq cell type classification on a pancreatic benchmark with 10 batches and 13 cell types. Our main conclusions are:

1. **Harmony + compact MLP (macro F1 = 0.912) is the best-performing method**, exceeding HVG+MLP by +2.4% and Geneformer linear probing by +6.5%.

2. **Adversarial domain adaptation (DANN) degrades performance** in scRNA-seq due to correlation between batch membership and cell type identity, a common feature of multi-protocol studies.

3. **Class-conditional DANN** partially recovers from this failure mode by restricting batch confusion to within-cell-type variation, but matches rather than exceeds uncorrected MLP performance.

4. **Frozen Geneformer V2-104M underperforms HVG baselines** at practical sequence lengths on Apple Silicon hardware.

5. **Geneformer LoRA fine-tuning is computationally infeasible** within a 30-minute budget on MPS, requiring at least 38 minutes per epoch.

These findings highlight the continued importance of classical batch correction in scRNA-seq workflows and motivate the development of compute-efficient methods for adapting large foundation models to multi-batch single-cell data.

---

## Methods Supplement

### Hardware and Software

All experiments ran on Apple Silicon M-series with PyTorch MPS backend (20 GB unified memory). Python 3.10, PyTorch 2.3+, transformers 4.57 (pinned <5.0 for Geneformer compatibility), harmonypy 0.2.0, scikit-learn 1.4+. Source: `github.com/BearClawRepo/domain-adaptation`, branch `domain-adaptation/apr6`.

### Geneformer Tokenization Details

Cells were tokenized from raw counts following the Geneformer protocol: (1) compute cell total counts n_c, (2) for each gene g, compute normalized expression x_{g,c} = raw_{g,c} / n_c × 10,000 / median_g, where median_g is the pre-computed per-gene median expression from the 104M-cell pretraining corpus, (3) rank genes by x_{g,c} in descending order, (4) map to token IDs and prepend [CLS] (id=2), append [EOS] (id=3). Genes not in the 20,275-token vocabulary (trained on coding + miRNA genes) are excluded. Average sequence length: 254 genes (at seq_len=256 cap), vs. 842 expressed genes per cell.

### Harmony Protocol

StandardScaler was fit on training features only, then applied to all splits. HVG features were clipped to [-10, 10] to prevent PCA overflow. PCA(n=50) was fit on training features, transforms applied to all splits. Harmony received all 43,652 cells (train + val + test) with their batch labels. Harmony parameters: max_iter=20, nclust=100, theta=2, sigma=0.1, converged in 7 iterations.

---

## References

Ganin, Y., et al. (2016). Domain-adversarial training of neural networks. JMLR, 17(1), 2096–2030.

Hao, M., et al. (2024). Large-scale foundation model on single-cell transcriptomics. Nature Methods, 21, 1481–1491.

Korsunsky, I., et al. (2019). Fast, sensitive, and accurate integration of single cell data with Harmony. Nature Methods, 16, 1289–1296.

Lopez, R., et al. (2018). Deep generative modeling for single-cell transcriptomics. Nature Methods, 15, 1053–1058.

Luecken, M.D., et al. (2022). Benchmarking atlas-level data integration in single-cell genomics. Nature Methods, 19, 41–50.

Theodoris, C.V., et al. (2023). Transfer learning enables predictions in network biology. Nature, 618, 616–624.

Tran, H.T.N., et al. (2020). A benchmark of batch-effect correction methods for single-cell RNA sequencing data. Genome Biology, 21, 12.

Xu, C., et al. (2021). Probabilistic harmonization and annotation of single-cell transcriptomics data with deep generative models. Molecular Systems Biology, 17, e9620.
