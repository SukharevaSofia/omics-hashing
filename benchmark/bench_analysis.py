"""
Shared helpers of the analysis scripts (classification_metrics.py,
summary_heatmap.py): loading settings and Jaccard matrices, matching tests to
references by species name, and per-matrix metrics.

A matrix has test genomes as rows and reference genomes as columns. The
"true" cell of a test is the reference with the same species name (the name
without the Ref_/Test_ prefix), so rows and columns do not have to be in the
same order.
"""
import os
import re

import numpy as np
import pandas as pd

FAMILY_ORDER = ["standard", "single", "prefix", "suffix", "ends", "periodic", "kraken2", "random", "seed", "gap",
                "gap_mask", "minimizer", "mask_then_minimizer", "minimizer_then_mask"]
CLOSE_METRICS = ["close_MF", "close_separation", "close_mean_margin", "close_min_margin", "close_roc_auc"]


def species(label):
    """ 'Test_E.coli_K-12' / 'Ref_E.coli_K-12.csv' -> 'E.coli_K-12' """
    return re.sub(r"\.csv$", "", re.sub(r"^(Ref|Test)_", "", str(label)))


def load_settings(path):
    df = pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)
    for col in ("k", "span", "weight"):
        df[col] = df[col].astype(int)
    return df.set_index("setting_id", drop=False)


def load_matrices(results_dir, settings):
    """ {setting_id: Jaccard DataFrame} of the finished settings, and the missing ids """
    matrices, missing = {}, []
    for sid in settings.index:
        path = os.path.join(results_dir, "jaccard", f"{sid}.csv")
        if os.path.exists(path):
            matrices[sid] = pd.read_csv(path, index_col=0).astype(float)
        else:
            missing.append(sid)
    return matrices, missing


def load_stats(results_dir, setting_ids):
    """ Per setting: mean hash table size and distinct values per valid window """
    rows = []
    for sid in setting_ids:
        path = os.path.join(results_dir, "stats", f"{sid}.tsv")
        if os.path.exists(path):
            s = pd.read_csv(path, sep="\t")
            rows.append({"setting_id": sid,
                         "distinct_values_mean": s["distinct_values"].mean(),
                         "distinct_per_window": (s["distinct_values"] / s["valid_windows"]).mean(),
                         "hash_seconds_mean": s["seconds"].mean()})
    return pd.DataFrame(rows).set_index("setting_id") if rows else pd.DataFrame()


def load_genome_sizes(results_dir: str, setting_id: str) -> pd.Series:
    """ Distinct values of every genome of one setting (stats/<setting_id>.tsv), indexed by genome name """
    path = os.path.join(results_dir, "stats", f"{setting_id}.tsv")
    return pd.read_csv(path, sep="\t").set_index("genome")["distinct_values"]


def containment_matrix(jaccard: pd.DataFrame, sizes: pd.Series) -> pd.DataFrame:
    """
    Test x Ref containment |T ∩ R| / |T| of a Jaccard matrix, given the distinct
    values of every genome. J = |T ∩ R| / (|T| + |R| - |T ∩ R|) gives
    |T ∩ R| = J (|T| + |R|) / (1 + J), so the benchmark can be compared with the
    containment scores of frame_query_benchmark.py without a second run.
    """
    test_sizes = sizes.loc[jaccard.index].to_numpy(dtype=float)[:, None]
    ref_sizes = sizes.loc[jaccard.columns].to_numpy(dtype=float)[None, :]
    shared = jaccard * (test_sizes + ref_sizes) / (1 + jaccard)
    return shared / test_sizes


def containment_metrics(results_dir: str, settings: pd.DataFrame) -> pd.DataFrame:
    """
    One row per setting: its settings.tsv columns and the matrix_metrics of its
    containment matrix. Raises ValueError if a setting has no results.
    """
    matrices, missing = load_matrices(results_dir, settings)
    if missing:
        raise ValueError(f"{len(missing)} settings have no Jaccard matrix in {results_dir}, e.g. {missing[0]}")
    rows = []
    for sid, jaccard in matrices.items():
        contained = containment_matrix(jaccard, load_genome_sizes(results_dir, sid))
        rows.append({**settings.loc[sid].to_dict(), **matrix_metrics(contained)})
    return pd.DataFrame(rows)


def truth_mask(df):
    """ Boolean matrix: True where test and reference are the same species """
    rows = [species(i) for i in df.index]
    cols = [species(c) for c in df.columns]
    truth = np.array([[r == c for c in cols] for r in rows])
    bad = [df.index[i] for i, n in enumerate(truth.sum(axis=1)) if n != 1]
    if bad:
        raise ValueError(f"tests without exactly one reference of the same species: {bad}")
    return truth


def subset(df, outgroup):
    """ Matrix without tests and references whose name contains outgroup """
    if not outgroup:
        return df
    key = outgroup.lower()
    rows = [i for i in df.index if key not in i.lower()]
    cols = [c for c in df.columns if key not in c.lower()]
    return df.loc[rows, cols]


# Small numpy versions of the sklearn metrics (same results, tested in
# src/test_benchmark.py): sklearn's input checks take ~0.1 s per call, which
# adds up to tens of minutes for thousands of 4 x 4 matrices.
def roc_auc(labels, scores):
    """ = sklearn.metrics.roc_auc_score: P(score of a positive > score of a negative), ties count 1/2 """
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


def _counts_at_thresholds(labels, scores):
    """ True and false positives at every distinct score threshold, highest threshold first """
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # last cell of every distinct score
    tp = np.cumsum(y)[last]
    return tp, last + 1 - tp


def precision_recall_points(labels, scores):
    """ Precision and recall at every distinct score threshold, highest threshold first """
    tp, fp = _counts_at_thresholds(labels, scores)
    return tp / (tp + fp), tp / max(labels.sum(), 1)


def roc_points(labels, scores):
    """ = sklearn.metrics.roc_curve(drop_intermediate=False): FPR and TPR from (0, 0) to (1, 1) """
    tp, fp = _counts_at_thresholds(labels, scores)
    return np.r_[0, fp / max(fp[-1], 1)], np.r_[0, tp / max(tp[-1], 1)]


def average_precision(labels, scores):
    """ = sklearn.metrics.average_precision_score: sum of (R_n - R_n-1) * P_n """
    precision, recall = precision_recall_points(labels, scores)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def best_f1(labels, scores):
    """ Highest F1 over all score thresholds """
    precision, recall = precision_recall_points(labels, scores)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    return float(f1.max())


def macro_scores(y_true, y_pred):
    """ = sklearn precision_recall_fscore_support(average='macro', zero_division=0)
    over the labels present in y_true or y_pred """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f = [], [], []
    for label in sorted(set(y_true) | set(y_pred)):
        tp = np.sum((y_true == label) & (y_pred == label))
        pred, true = np.sum(y_pred == label), np.sum(y_true == label)
        precision = tp / pred if pred else 0.0
        recall = tp / true if true else 0.0
        p.append(precision)
        r.append(recall)
        f.append(2 * tp / (pred + true) if tp else 0.0)
    return float(np.mean(p)), float(np.mean(r)), float(np.mean(f))


def _basic(df):
    """ Metrics that need only the matrix itself """
    S = df.to_numpy(dtype=float)
    truth = truth_mask(df)
    diag, off = S[truth], S[~truth]  # diag is in row order: one value per test
    best_other = np.where(truth, -np.inf, S).max(axis=1) if S.shape[1] > 1 else np.full(len(S), np.nan)
    margins = diag - best_other
    return S, truth, diag, off, margins


def matrix_metrics(df, outgroup=None):
    """
    Scalar metrics of one Test x Ref Jaccard matrix.

    MT, MF               mean Jaccard of same-species / different-species cells
    separation           MT - MF  (replaces multiclass_f1's MT / (1 - MF), which
                         grows when MF grows, i.e. ranks worse separation higher)
    mean/min_margin      J(test, true ref) - max J(test, other ref), per test;
                         min_margin > 0 means every test is classified correctly
    top1_accuracy,
    macro_precision/recall/f1
                         each test is assigned to the reference with the highest
                         Jaccard (a tie with the true reference counts as wrong)
    roc_auc, average_precision, best_f1
                         all cells as a binary "same species?" problem, scored by
                         Jaccard; best_f1 = F1 at the best threshold
    close_*              the same without the outgroup (a distant species makes
                         MF and the AUC look good regardless of the setting)
    """
    S, truth, diag, off, margins = _basic(df)
    cols = np.array([species(c) for c in df.columns])
    y_true = [species(i) for i in df.index]
    correct = margins > 0
    others = np.where(truth, -np.inf, S)
    y_pred = [y_true[i] if correct[i] else cols[others[i].argmax()] for i in range(len(S))]
    precision, recall, f1 = macro_scores(y_true, y_pred)
    labels, scores = truth.ravel(), S.ravel()

    m = {
        "MT": diag.mean(), "MF": off.mean(), "separation": diag.mean() - off.mean(),
        "mean_margin": np.nanmean(margins), "min_margin": np.nanmin(margins),
        "top1_accuracy": correct.mean(),
        "macro_precision": precision, "macro_recall": recall, "macro_f1": f1,
        "roc_auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "best_f1": best_f1(labels, scores),
    }

    # close_* stay NaN when there is no outgroup or it matches no genome
    m.update(dict.fromkeys(CLOSE_METRICS, np.nan))
    close = subset(df, outgroup)
    if close.shape != df.shape and min(close.shape) > 1:
        _, c_truth, c_diag, c_off, c_margins = _basic(close)
        c_labels, c_scores = c_truth.ravel(), close.to_numpy(dtype=float).ravel()
        m.update({
            "close_MF": c_off.mean(), "close_separation": c_diag.mean() - c_off.mean(),
            "close_mean_margin": np.nanmean(c_margins), "close_min_margin": np.nanmin(c_margins),
            "close_roc_auc": roc_auc(c_labels, c_scores),
        })
    return m


def per_test_table(sid, df):
    """ One row per test genome: true and best competing reference, margin """
    S, truth, diag, _, margins = _basic(df)
    others = np.where(truth, -np.inf, S)
    rows = []
    for i, test in enumerate(df.index):
        j = others[i].argmax()
        rows.append({"setting_id": sid, "test": test, "true_ref": df.columns[truth[i].argmax()],
                     "jaccard_true": diag[i], "best_other_ref": df.columns[j],
                     "jaccard_best_other": S[i, j], "margin": margins[i], "correct": margins[i] > 0})
    return rows


def baseline_ids(settings, mode="k"):
    """
    Baseline (standard k-mer) setting for every setting:
      mode 'k'      standard k-mer with the same k (the k-mer the mask is applied
                    to; for gap/seed settings the k-mer with the same weight)
      mode 'weight' standard k-mer whose length equals the number of used bases
    Returns {setting_id: baseline id}; settings without a matching standard row get None.
    """
    std = settings[settings["family"] == "standard"]
    by_k = dict(zip(std["k"], std.index))
    key = settings["k"] if mode == "k" else settings["weight"]
    return {sid: by_k.get(v) for sid, v in zip(settings.index, key)}


def param_sort_key(param):
    """ Natural order of params: '2_10' after '2_9', names alphabetically """
    return [int(x) if x.isdigit() else x for x in re.split(r"[_]", str(param))]
