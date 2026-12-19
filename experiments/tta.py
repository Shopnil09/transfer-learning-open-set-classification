"""Test-time augmentation (TTA) for DINOv2 ViT-S on the mock rounds.

What it does: compares three modes, over seeds 0-2 (LP_SEEDS) and mock rounds 1-3:
  clean  the usual outputs, from the clean view only;
  head   head logits averaged over the clean view and the 5 cached augmented views (T refitted); distances from the clean view;
  all    as head, and the distance clues also use the mean of the unit-length view features.
TTA modes add an "agree" score: the share of views whose top class matches the averaged logits.
It prints the mean subclass-gate AUROC of each score, then the mock-round accuracies (%) with the knn superclass
gate for the subclass gates msp_sub+knn, top2+cknn_rel, top2+cknn_rel+agree and agree+cknn_rel.

Needs: data/raw/ (train_data.csv), data/splits.json, features/dinov2.pt (with z_aug), and
outputs/lp/dinov2/{1,2,3}/seed{0,1,2}.npz from train_head.py.

Run from the repo root:
    .venv/bin/python experiments/tta.py

Supports the report's ideas that did not help (test-time augmentation).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

# Repo root on the import path, so the main modules import when run as experiments/<script>.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FEATURES, OUTPUTS, SPLITS, N_AUG, PI_TEST_SUP, PI_TEST_SUB, N_SUB, LP_SEEDS
from data import labeled_table, sub_to_super
from evaluate import mock_rounds, round_scores, score_names, fit_on_rounds, score_matrix, evaluate_pair
from gates import fit_temperature, superclass_probs, gate_prob, prior_shift, combine, unit_rows, stretch
from train_head import rows_of

backbone = "dinov2"
table = labeled_table()
splits = json.loads(SPLITS.read_text())
features = torch.load(FEATURES / f"{backbone}.pt", weights_only=True)
z = features["z"].numpy()
z_aug = features["z_aug"].numpy()
sub_all = table["subclass"].to_numpy()
s2s = sub_to_super()


def views_of(rows):
    """Clean view plus the N_AUG cached augmented views of each row: (n_views, n, D)."""
    views = [z[rows]]
    for j in range(N_AUG):
        views.append(z_aug[rows, j])
    return np.stack(views)


def tta_outputs(arrays, rows, fit_rows_mask, y_fit, mode):
    """Head outputs averaged over views; mode 'head' keeps clean z for distances, 'all' averages z too."""
    V = views_of(rows)
    W, b, mean, std = arrays["W"], arrays["b"], arrays["mean"], arrays["std"]
    logits_v = ((V - mean) / std) @ W.T + b
    logits = logits_v.mean(axis=0).astype(np.float64)
    T = fit_temperature(logits[fit_rows_mask], y_fit)
    p_sub = softmax(logits / T, axis=1)
    top = logits.argmax(axis=1)
    agree = (logits_v.argmax(axis=2) == top[None, :]).mean(axis=0)
    z_query = z[rows]
    if mode == "all":
        z_query = unit_rows(V.reshape(-1, V.shape[2])).reshape(V.shape).mean(axis=0)
    return logits, T, p_sub, agree, z_query


def tta_rounds(seed, mode):
    rounds = mock_rounds(backbone, seed, features, table, splits, "lp", None, False)
    if mode == "clean":
        return rounds
    for r, d in rounds.items():
        arrays = np.load(OUTPUTS / "lp" / backbone / r / f"seed{seed}.npz")
        assert np.allclose(((z[d["rows"]] - arrays["mean"]) / arrays["std"]) @ arrays["W"].T + arrays["b"], arrays["eval_logits"], atol=1e-3)
        is_seen = d["group"] == "seen"
        logits, T, p_sub, agree, z_query = tta_outputs(arrays, d["rows"], is_seen, d["y_sub"][is_seen], mode)
        d["logits"], d["T"], d["p_sub"] = logits, T, p_sub
        d["P_sup"] = superclass_probs(p_sub, d["col_super"])
        album_rows = rows_of(features, splits["rounds"][r]["train_ids"])
        album_cols = np.searchsorted(d["classes"], sub_all[album_rows])
        d["scores"] = round_scores(d, z_query, z[album_rows], album_cols)
        d["scores"]["agree"] = agree
    return rounds


specs = ["msp_sub+knn", "top2+cknn_rel", "top2+cknn_rel+agree", "agree+cknn_rel"]
rows_out = []
auc_out = []
for mode in ["clean", "head", "all"]:
    for seed in LP_SEEDS:
        rounds = tta_rounds(seed, mode)
        for r, d in rounds.items():
            pile = d["group"] != "novel_super"
            novel = d["group"][pile] == "novel_sub"
            names = ["top2", "cknn_rel", "knn5"]
            if mode != "clean":
                names.append("agree")
            for name in names:
                auc_out.append({"mode": mode, "score": name, "auroc": roc_auc_score(novel, -d["scores"][name][pile])})
            for spec in specs:
                if "agree" in spec and mode == "clean":
                    continue
                m = evaluate_pair(rounds, r, score_names("knn"), score_names(spec))
                m.update({"mode": mode, "seed": seed, "round": r, "spec": spec})
                rows_out.append(m)
auc = pd.DataFrame(auc_out).groupby(["mode", "score"])["auroc"].mean().unstack()
print("subclass-gate AUROC (dinov2, mean over seeds and rounds):")
print(auc.round(3).to_string())
t = pd.DataFrame(rows_out).groupby(["mode", "spec"])[["sup_acc", "sup_acc_seen", "sup_acc_unseen", "sub_acc", "sub_acc_seen", "sub_acc_unseen", "sub_ce"]].mean()
cols = ["sup_acc", "sup_acc_seen", "sup_acc_unseen", "sub_acc", "sub_acc_seen", "sub_acc_unseen"]
t[cols] = t[cols] * 100
print("\nmock rounds, knn superclass gate:")
print(t.round(2).to_string())
