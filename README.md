# Indonesian–English Code-Mixed Cyberbullying Detection

Code and data accompanying the paper *"Is Multimodal Feature Fusion Necessary?
A Multi-Seed Ablation Study of XLM-RoBERTa for Indonesian–English Code-Mixed
Cyberbullying Detection."*

> **Note on versions.** The dataset is released in a **deduplicated,
> leakage-free** form (`data/clean/`) — these are the splits used in the paper's
> reported experiments. The original, pre-deduplication splits are retained under
> `data/raw/` only so that the data-cleaning step is fully reproducible.

## Repository structure

```
.
├── README.md
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT (source code)
├── LICENSE-DATASET.md            # CC BY 4.0 (dataset & annotations)
├── configs/
│   ├── seeds.txt                 # the 10 random seeds
│   └── hyperparameters.md        # final hyperparameters (Table 2)
├── data/
│   ├── clean/                    # leakage-free splits used in the paper
│   │   ├── train_clean.xlsx          (8,181)
│   │   ├── val_clean.xlsx            (2,045)
│   │   ├── test_clean.xlsx           (2,557)
│   │   └── dataset_clean_full.csv    (12,783, before splitting)
│   └── raw/                      # original pre-dedup splits (archival, superseded)
│       ├── train_data.xlsx / val_data.xlsx / test_data.xlsx
│       └── *_with_codemixed_preprocessing.xlsx
├── notebooks/
│   ├── multi_seed_ablation.ipynb      # main experiments (3 configs × 10 seeds)
│   ├── ablation_evaluation.ipynb
│   ├── baselines_clean_rerun.ipynb       # baselines on the clean data
│   └── leakage_free_rerun_IJIES_20265900_jupyter.ipynb
├── results/
│   └── clean_test_predictions.csv        # per-seed test predictions behind Tables 7-9 (30 runs x 2,557 tweets)
└── src/
    ├── make_clean_dataset.py     # builds the clean splits from the raw data (dedup + re-split)
    ├── audit_and_sensitivity.py  # near-duplicate audit, strict-subset robustness check, sensitivity analysis
    └── sanitize_for_release.py   # anonymization used to produce the released files
```

## Reproducing the experiments

1. Install dependencies: `pip install -r requirements.txt`
2. (Optional) rebuild the clean splits from the raw data:
   `python src/make_clean_dataset.py`
3. (Optional) reproduce the near-duplicate audit and the sensitivity analysis from the saved predictions:
   `python src/audit_and_sensitivity.py --data_dir data/clean --predictions results/clean_test_predictions.csv`
4. Run `notebooks/02_multi_seed_ablation.ipynb` for the main multi-seed ablation,
   and `notebooks/baselines_clean_rerun.ipynb` for the baseline comparison.
   The 10 seeds are in `configs/seeds.txt`; the final hyperparameters are in
   `configs/hyperparameters.md` (Table 2 of the paper).

## Dataset (clean splits used in the paper)

| File | Rows | Purpose |
|------|-----:|---------|
| `data/clean/train_clean.xlsx` | 8,181 | Training split |
| `data/clean/val_clean.xlsx`   | 2,045 | Validation split |
| `data/clean/test_clean.xlsx`  | 2,557 | Test split |
| `data/clean/dataset_clean_full.csv` | 12,783 | Full deduplicated corpus (before splitting) |
| `src/make_clean_dataset.py`  | — | Runnable script that builds the clean splits from the raw data |

**Total: 12,783 unique annotated tweets.** Stratified splits are 64% / 16% / 20%.
Class balance: **6,385 cyberbullying (label 1)** and **6,398 non-cyberbullying
(label 0)**.

**Annotation.** The corpus was labeled by **two annotators**; no third
annotator took part (earlier documentation that mentioned three annotators was
an error). An **agreement subset** was first labeled independently by both
annotators with the binary label (cyberbullying / non-cyberbullying).
**Cohen's κ = 0.89** was computed from the observed and chance agreement between
the two annotators' labels on the doubly-labeled items. Once agreement was
satisfactory, labeling was extended to the full corpus.

Per-split class distribution:

| Split | n | label 0 (non-bullying) | label 1 (bullying) |
|-------|----:|----:|----:|
| Train | 8,181 | 4,095 | 4,086 |
| Validation | 2,045 | 1,023 | 1,022 |
| Test | 2,557 | 1,280 | 1,277 |
| **Total** | **12,783** | **6,398** | **6,385** |

Cross-split exact-text overlap: **0** (verified).

## Data cleaning & de-duplication

The clean splits are produced from the original annotated data by
`src/make_clean_dataset.py`:

1. Concatenate the original train/val/test files (13,677 rows).
2. Remove exact-duplicate tweets on `tweet_clean_codemixed` (keep first
   occurrence) → **894 duplicate copies removed** → **12,783 unique tweets**.
   Where duplicate copies carried conflicting labels, the first occurrence's
   label is kept.
3. Re-split with stratification by label into train/validation/test (64/16/20),
   `random_state = 42`. Because every tweet text is now unique, the partitions
   are **text-disjoint by construction**.
4. Zero cross-split exact-text overlap is asserted at the end.

**Near-duplicate audit.** The splits are disjoint at the level of exact tweet
text (0 of 2,045 validation and 0 of 2,557 test tweets share exact text with a
training tweet). After lower-casing and removing user/URL placeholders and
punctuation, 6 validation and 12 test tweets coincide with a training tweet; 81
test tweets (3.2%) and 80 validation tweets (3.9%) have a training tweet with a
character 3–5-gram TF-IDF cosine similarity of at least 0.80 (47 test tweets,
1.8%, at 0.90). `src/audit_and_sensitivity.py` reproduces these counts. The data
are de-identified and carry no author, thread or conversation identifiers, so
author-level (source-disjoint) partitioning could not be defined or verified.

**Caveats.** Only *exact* duplicates are removed; near-duplicates (paraphrases
or near-copies) may remain — they were not removed because TF-IDF cosine
thresholds can discard genuinely distinct short tweets. Author-/user-level
disjointness could not be enforced because the released data is de-identified
(no author identifiers).

## Column dictionary

| Column | Description |
|--------|-------------|
| `label` | 1 = cyberbullying, 0 = non-cyberbullying |
| `tweet_clean` | Normalized text (lowercased, mentions/URLs removed, slang normalized) |
| `tweet_clean_codemixed` | Cleaned text used for the code-mixing analysis and TF-IDF features |
| `lang_per_word` | Per-token language tags, e.g. `[id] kata [en] word` |
| `tweet_for_model` | Model input text, **anonymized**: usernames → `@USER`, links → `HTTPURL` |

## Original splits (archival)

The pre-deduplication splits used in earlier drafts are kept under `data/raw/`
for transparency:

| File | Rows |
|------|-----:|
| `train_data.xlsx` (+ `..._with_codemixed_preprocessing.xlsx`) | 8,752 |
| `val_data.xlsx`   (+ `..._with_codemixed_preprocessing.xlsx`) | 2,189 |
| `test_data.xlsx`  (+ `..._with_codemixed_preprocessing.xlsx`) | 2,736 |

These contained exact-duplicate tweets and some train/test text overlap; they
are **superseded by the clean splits above** and are provided only so the
cleaning step is fully reproducible.

## Privacy and Terms of Service

To respect the source platform's Terms of Service and to protect user privacy,
this release **does not contain the raw tweet text or any account
identifiers**. All user mentions have been replaced with the placeholder
`@USER` and all URLs with `HTTPURL`. No usernames, user IDs, or e-mail
addresses are included. The raw, unnormalized `tweet` column present in the
authors' internal files has been removed. `src/sanitize_for_release.py`
documents exactly how the released files were produced from the internal
annotated data.

## Citation

If you use this code or dataset, please cite the accompanying paper (details to
be added upon publication).

## License

This repository uses two licenses:

- **Source code** — [MIT License](LICENSE)
- **Dataset & annotations** — [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATASET.md)
