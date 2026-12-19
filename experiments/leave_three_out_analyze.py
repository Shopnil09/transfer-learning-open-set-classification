"""Leave-three-out rounds, step 2 of 2: compare superclass gates and the two-head average, and forecast v5.

What it does: reads outputs/leave_three_out/clues.npz and scores these superclass gates:
  S0  the v1 gate (ViT-S knn5, the fitted values from results/submissions.csv), unchanged;
  S1  knn5 refitted on the clues, and A1-A5 with extra clues (prototype, top-50 mean, softmax confidence,
      predicted-superclass offsets), each fitted with the held-out round left out.
Each runs with the ViT-S superclass probabilities (P_sup S) and, for S0, A1 and A3, with the ViT-S and ViT-B
probabilities averaged (S+B). For each it prints the AUROC of new animals vs. new subclasses, false alarms and
wrong-superclass rates on hidden subclasses (%), test labels changed against S0, and a leaderboard forecast
anchored to v1's score (95.27 seen / 97.82 unseen). "S0 ... S+B" is the v5 final entry.

Needs: outputs/leave_three_out/clues.npz from leave_three_out_build.py.

Run from the repo root, after the build step:
    .venv/bin/python experiments/leave_three_out_analyze.py

Supports the report's superclass error analysis, the extra superclass clues that did not help, and the v5 final entry.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Repo root on the import path, so config imports when run as experiments/<script>.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUTPUTS

g = dict(np.load(OUTPUTS / "leave_three_out" / "clues.npz"))
LB_SEEN, LB_UNSEEN, LB_OVERALL = 95.27, 97.82, 95.99
W_KB, W_NB, W_NA = 0.213, 0.505, 0.282
for grp in ["nb", "na", "kb", "te"]:
    p = np.clip(g[f"{grp}_P_S"].max(axis=1), 1e-6, 1 - 1e-6)
    g[f"{grp}_msp"] = logit(p)
    c_hat = g[f"{grp}_P_S"].argmax(axis=1)
    g[f"{grp}_isdog"] = (c_hat == 1).astype(float)
    g[f"{grp}_isrep"] = (c_hat == 2).astype(float)

VARIANTS = {
    "S0 v1 gate (knn5, fixed)": None,
    "S1 knn5 refit": ["knn5"],
    "A1 knn5 + proto": ["knn5", "proto"],
    "A2 knn5 + knn50": ["knn5", "knn50"],
    "A3 knn5 + knn50 + proto": ["knn5", "knn50", "proto"],
    "A4 knn5 + msp_sup": ["knn5", "msp"],
    "A5 knn5 + predicted-superclass offsets": ["knn5", "isdog", "isrep"],
}


def X(grp: str, cols: list) -> np.ndarray:
    columns = []
    for c in cols:
        columns.append(g[f"{grp}_{c}"])
    return np.column_stack(columns)


def pile(cols: list, drop_nb_fold: int, drop_na_fold: int) -> tuple:
    """Fitting pile weighted to the test mix: new animals 0.282 (equal per round), known breeds 0.213, new breeds 0.505."""
    keep_nb = g["nb_fold"] != drop_nb_fold
    keep_na = g["na_fold"] != drop_na_fold
    S = np.vstack([X("na", cols)[keep_na], X("kb", cols), X("nb", cols)[keep_nb]])
    y = np.concatenate([np.ones(keep_na.sum()), np.zeros(len(g["kb_knn5"])), np.zeros(keep_nb.sum())])
    w_na = np.zeros(keep_na.sum())
    folds = g["na_fold"][keep_na]
    for f in np.unique(folds):
        w_na[folds == f] = W_NA / len(np.unique(folds)) / np.sum(folds == f)
    w_kb = np.full(len(g["kb_knn5"]), W_KB / len(g["kb_knn5"]))
    w_nb = np.full(keep_nb.sum(), W_NB / keep_nb.sum())
    w = np.concatenate([w_na, w_kb, w_nb])
    return S, y, w / w.mean()


def fit(cols: list, drop_nb_fold: int, drop_na_fold: int) -> tuple:
    S, y, w = pile(cols, drop_nb_fold, drop_na_fold)
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(S, y, sample_weight=w)
    # The pile is weighted to novel share 0.282; shift to the 0.28 prior used everywhere else.
    shift = logit(0.28) - logit(0.282)
    return model.coef_[0], model.intercept_[0] + shift


def q_of(name: str, grp: str, rows: np.ndarray, fitted: tuple) -> np.ndarray:
    if VARIANTS[name] is None:
        a, b = -76.988525390625, 32.67555618286133 + logit(0.28) - logit(0.6401200001926592)
        return expit(a * g[f"{grp}_knn5"][rows] + b)
    a, b = fitted
    return expit(X(grp, VARIANTS[name])[rows] @ a + b)


def labels(q: np.ndarray, P: np.ndarray) -> np.ndarray:
    known = (1 - q)[:, None] * P
    return np.column_stack([known, q]).argmax(axis=1)


def evaluate(name: str, P_key: str) -> dict:
    cols = VARIANTS[name]
    q_nb = np.zeros(len(g["nb_knn5"]))
    for f in np.unique(g["nb_fold"]):
        rows = g["nb_fold"] == f
        fitted = None if cols is None else fit(cols, f, -1)
        q_nb[rows] = q_of(name, "nb", rows, fitted)
    q_na = np.zeros(len(g["na_knn5"]))
    for f in np.unique(g["na_fold"]):
        rows = g["na_fold"] == f
        fitted = None if cols is None else fit(cols, -1, f)
        q_na[rows] = q_of(name, "na", rows, fitted)
    fitted = None if cols is None else fit(cols, -1, -1)
    q_kb = q_of(name, "kb", np.arange(len(g["kb_knn5"])), fitted)
    q_te = q_of(name, "te", np.arange(len(g["te_knn5"])), fitted)
    P = {}
    for grp in ["nb", "kb", "te", "na"]:
        if P_key == "S":
            P[grp] = g[f"{grp}_P_S"]
        else:
            P[grp] = (g[f"{grp}_P_S"] + g[f"{grp}_P_B"]) / 2
    lab_nb = labels(q_nb, P["nb"])
    lab_kb = labels(q_kb, P["kb"])
    lab_te = labels(q_te, P["te"])
    lab_na = labels(q_na, P["na"])
    fa_nb = np.mean(lab_nb == 3)
    wk_nb = np.mean((lab_nb < 3) & (lab_nb != g["nb_sup"]))
    fa_kb = np.mean(lab_kb == 3)
    wk_kb = np.mean((lab_kb < 3) & (lab_kb != g["kb_sup"]))
    flag_te = np.mean(lab_te == 3)
    seen = 1 - (W_KB * (fa_kb + wk_kb) + W_NB * (fa_nb + wk_nb)) / (W_KB + W_NB)
    fa_all = (W_KB * fa_kb + W_NB * fa_nb) / (W_KB + W_NB)
    unseen = (flag_te - (W_KB + W_NB) * fa_all) / W_NA
    auroc = roc_auc_score(np.concatenate([np.ones(len(q_na)), np.zeros(len(q_nb))]), np.concatenate([q_na, q_nb]))
    return {"variant": name, "P_sup": P_key, "auroc_na_vs_nb": auroc, "fa_new_breed": 100 * fa_nb, "wrong_sup_new_breed": 100 * wk_nb,
            "fa_known_breed": 100 * fa_kb, "wrong_sup_known_breed": 100 * wk_kb, "mock_miss_new_animal": 100 * np.mean(lab_na != 3),
            "test_flagged": 100 * flag_te, "seen_raw": 100 * seen, "unseen_raw": 100 * unseen, "labels_te": lab_te}


rows = []
for name in VARIANTS:
    rows.append(evaluate(name, "S"))
for name in ["S0 v1 gate (knn5, fixed)", "A1 knn5 + proto", "A3 knn5 + knn50 + proto"]:
    rows.append(evaluate(name, "S+B"))
t = pd.DataFrame(rows)
anchor = t.iloc[0]
off_seen = LB_SEEN - anchor["seen_raw"]
off_unseen = LB_UNSEEN - anchor["unseen_raw"]
t["LB_seen"] = t["seen_raw"] + off_seen
t["LB_unseen"] = t["unseen_raw"] + off_unseen
t["LB_overall"] = (W_KB + W_NB) * t["LB_seen"] + W_NA * t["LB_unseen"]
base = anchor["labels_te"]
changed = []
for lab in t["labels_te"]:
    changed.append(int(np.sum(lab != base)))
t["test_labels_changed"] = changed
pd.set_option("display.width", 250)
print(f"anchor (v1 gate): raw seen {anchor['seen_raw']:.2f} vs LB {LB_SEEN} (offset {off_seen:+.2f}); raw unseen {anchor['unseen_raw']:.2f} vs LB {LB_UNSEEN} (offset {off_unseen:+.2f}); test flagged {anchor['test_flagged']:.2f}%")
cols = ["variant", "P_sup", "auroc_na_vs_nb", "fa_new_breed", "wrong_sup_new_breed", "fa_known_breed", "mock_miss_new_animal", "test_flagged", "test_labels_changed", "LB_seen", "LB_unseen", "LB_overall"]
print(t[cols].round(3).to_string(index=False))
