#!/usr/bin/env python3
"""
Near-duplicate audit, strict-subset robustness check, and sensitivity analysis.

Reproduces the numbers reported in Sections 3.1 and 4.6 of the paper.

Usage:
    python src/audit_and_sensitivity.py \
        --data_dir data/clean \
        --predictions results/clean_test_predictions.csv

Inputs
    data/clean/{train,val,test}_clean.xlsx   leakage-free splits (column: tweet_for_model, label)
    clean_test_predictions.csv               per-seed test predictions
                                             (columns: config, seed, idx, y_true, y_pred, y_prob),
                                             idx = row position in test_clean.xlsx

What it does
    1. Audit: counts val/test tweets that (a) match a training tweet after text normalization, or
       (b) have a close neighbour in train (character 3-5-gram TF-IDF cosine similarity).
       The data are de-identified (no author IDs), so near-duplicate groups are the only
       available proxy for "same source"; author-level disjointness cannot be verified.
    2. Robustness: recomputes the per-seed macro-F1 and all pairwise tests on the test subset
       without close train neighbours (no retraining; predictions are reused).
    3. Sensitivity: minimum detectable paired difference at 80% power and the number of seeds
       needed for 1.0 pp and 0.5 pp, from the observed SD of the paired differences.
"""
import argparse
import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

PAIRS = [
    ("baseline_full", "no_stat_no_tfidf"),
    ("no_stat_no_tfidf", "no_stat_no_freezing"),
    ("baseline_full", "no_stat_no_freezing"),
]
N_SEEDS = 10


def norm(t: str) -> str:
    t = t.lower()
    t = re.sub(r"@user|httpurl", "", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def power_paired_t(delta, sd, m, alpha=0.05):
    se = sd / np.sqrt(m)
    tc = stats.t.ppf(1 - alpha / 2, m - 1)
    nc = delta / se
    return 1 - stats.nct.cdf(tc, m - 1, nc) + stats.nct.cdf(-tc, m - 1, nc)


def tost_p(diff, delta):
    n = len(diff)
    se = diff.std(ddof=1) / np.sqrt(n)
    m = diff.mean()
    p_lo = 1 - stats.t.cdf((m + delta) / se, n - 1)
    p_hi = stats.t.cdf((m - delta) / se, n - 1)
    return max(p_lo, p_hi)


def seed_f1(pred, mask):
    out = {}
    for (cfg, seed), g in pred.groupby(["config", "seed"]):
        g = g.sort_values("idx")
        m = mask[g["idx"].values]
        out[(cfg, seed)] = f1_score(g["y_true"].values[m], g["y_pred"].values[m], average="macro")
    return pd.Series(out).unstack(0)


def report_tests(F, title):
    print(f"\n== {title} ==")
    print("mean F1 (%):", (F.mean() * 100).round(2).to_dict())
    print("SD   F1 (pp):", (F.std(ddof=1) * 100).round(2).to_dict())
    for a, b in PAIRS:
        d = (F[a] - F[b]).values
        sd = d.std(ddof=1)
        w = stats.wilcoxon(d, method="exact", zero_method="wilcox").pvalue
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=sd / np.sqrt(len(d)))
        print(
            f"{a} - {b}: dF1={d.mean()*100:+.2f} pp  95% CI [{lo*100:+.2f}, {hi*100:+.2f}]  "
            f"dz={d.mean()/sd:+.2f}  Wilcoxon p={w:.3f}  "
            f"TOST(1.0pp) p={tost_p(d, 0.010):.3f}  TOST(0.5pp) p={tost_p(d, 0.005):.3f}"
        )


def sensitivity(F):
    print("\n== Sensitivity analysis (paired t approximation, alpha=0.05 two-sided, power=0.80) ==")
    grid = np.linspace(0.0005, 0.05, 4000)
    for a, b in PAIRS:
        d = (F[a] - F[b]).values
        sd = d.std(ddof=1)
        mde = next(x for x in grid if power_paired_t(x, sd, N_SEEDS) >= 0.80)

        def n_req(delta):
            return next(m for m in range(3, 5000) if power_paired_t(delta, sd, m) >= 0.80)

        print(
            f"{a} vs {b}: SD of paired differences={sd*100:.2f} pp  "
            f"MDE(n={N_SEEDS})={mde*100:.2f} pp  seeds for 1.0 pp={n_req(0.010)}  seeds for 0.5 pp={n_req(0.005)}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/clean")
    ap.add_argument("--predictions", required=True)
    args = ap.parse_args()

    D = {s: pd.read_excel(f"{args.data_dir}/{s}_clean.xlsx") for s in ["train", "val", "test"]}
    N = {s: [norm(t) for t in D[s]["tweet_for_model"].astype(str)] for s in D}

    print("== Near-duplicate audit ==")
    exact_tr = set(D["train"]["tweet_clean_codemixed"].astype(str))
    for s in ["val", "test"]:
        ex = sum(t in exact_tr for t in D[s]["tweet_clean_codemixed"].astype(str))
        nm = sum(t in set(N["train"]) for t in N[s])
        print(f"{s}: exact-text overlap with train = {ex}/{len(D[s])}; normalized-text overlap = {nm}/{len(D[s])}")

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit(N["train"] + N["val"] + N["test"])
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.transform(N["train"]))
    sims = {}
    for s in ["val", "test"]:
        dist, _ = nn.kneighbors(vec.transform(N[s]))
        sims[s] = 1 - dist[:, 0]
        row = "  ".join(f">={th}: {(sims[s] >= th).sum()} ({(sims[s] >= th).mean()*100:.1f}%)" for th in [0.95, 0.90, 0.85, 0.80])
        print(f"{s}: max cosine similarity to a train tweet -> {row}")

    pred = pd.read_csv(args.predictions)
    te = D["test"]
    g = pred[(pred.config == PAIRS[0][0]) & (pred.seed == pred.seed.iloc[0])].sort_values("idx")
    assert (g["y_true"].values == te["label"].values).all(), "prediction rows do not align with test_clean.xlsx"

    full = np.ones(len(te), bool)
    F_full = seed_f1(pred, full)
    report_tests(F_full, f"FULL test set (n={full.sum()})")
    for th in (0.80, 0.90):
        mask = sims["test"] < th
        report_tests(seed_f1(pred, mask), f"STRICT test subset: cosine < {th} to every train tweet (n={mask.sum()})")
    sensitivity(F_full)


if __name__ == "__main__":
    main()
