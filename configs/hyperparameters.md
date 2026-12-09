# Hyperparameter Settings

This file documents the exact configuration used for **all reported experiments**
in the paper *"Is Multimodal Feature Fusion Necessary? A Multi-Seed Ablation Study
of XLM-RoBERTa for Indonesian–English Code-Mixed Cyberbullying Detection."*

The values below correspond to **Table 2** of the manuscript. Hyperparameters were
tuned on the validation set with Optuna (TPE sampler); the configuration reported
here is the final one applied to every run. The Optuna search setup is included in
the notebooks.

## Model backbone

- **Encoder:** `xlm-roberta-base` (HuggingFace Transformers)
- **Task:** binary classification (cyberbullying vs. non-cyberbullying)
- **Fusion (full model):** concatenation of the `[CLS]` representation with a
  TF-IDF branch and a statistical (language-tag) branch, followed by a
  classification head.

## Final hyperparameters (Table 2)

| Parameter | Description | Value |
|---|---|---|
| Maximum sequence length | Maximum length of input tokens | 128 |
| Dropout rate | Regularization strength | 0.38 |
| Learning rate | AdamW optimizer learning rate | 4.69e-05 |
| Weight decay | L2 regularization coefficient | 1.5e-04 |
| Batch size | Training batch size | 32 |
| TF-IDF features | Word-level features | 1,750 |
| Classifier hidden dim | Classification head size | 224 |
| TF-IDF hidden dim | TF-IDF branch size | 64 |
| Statistical hidden dim | Statistical branch size | 32 |
| Training epochs | Maximum epochs (early stopping) | 30 |

## Fixed training configuration

- **Optimizer:** AdamW
- **Loss function:** standard cross-entropy
  *(The advanced training strategies — Focal Loss, R-Drop, LLRD, EMA — were used
  only in a separate preliminary single-run model and are **not** part of the
  multi-seed ablation.)*
- **Early stopping:** on validation F1, maximum 30 epochs
- **Layer freezing (frozen configurations):** the embedding layer and the first
  6 encoder layers of XLM-RoBERTa are frozen; the remaining layers and the
  classification head are fine-tuned.

## Ablation configurations

The multi-seed ablation compares three configurations, each trained over the ten
seeds listed in `seeds.txt`:

| Configuration | Feature fusion | Layer freezing | Notes |
|---|---|---|---|
| `baseline_full` | TF-IDF + statistical | Yes | Full hybrid fusion model |
| `no_stat_no_tfidf` | None (plain XLM-R + head) | Yes | **Proposed** simplified model |
| `no_stat_no_freezing` | None (plain XLM-R + head) | No | Plain XLM-R, fully fine-tuned |

## Data splits (leakage-free)

Results are reported on the **deduplicated, source-disjoint** partitions:

- Total unique tweets after deduplication: **12,783** (894 exact duplicates removed)
- Train / Validation / Test: **8,181 / 2,045 / 2,557** (≈ 64 / 16 / 20), stratified
- Zero cross-split exact-text overlap (verified programmatically)

## Reproducibility

- **Seeds:** see `seeds.txt` (42, 123, 456, 789, 2025, 7, 2024, 99, 2026, 314).
  Each seed is applied to Python, NumPy, and PyTorch before training.
- **Environment:** see `requirements.txt`. For byte-level reproducibility, also
  commit a `pip freeze` lockfile from your actual run.
- **Code:** preprocessing, deduplication / re-split, training, evaluation, and
  statistical analysis are provided in the notebooks in this repository.
