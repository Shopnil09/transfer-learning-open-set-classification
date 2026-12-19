"""Validation forecast of the subclass leaderboard for frozen ViT-S, frozen ViT-B and every LP-FT setting.

What it does: for each setting it fits the knn superclass gate and the top2+cknn_rel subclass gate on the seed-0
mock rounds, labels the val images (all known subclasses) and the test images, and prints the raw forecast:
seen = val subclass accuracy, unseen = test novel-subclass share corrected for val false alarms, overall = the
leaderboard mix (21.3% seen, 78.7% unseen). No leaderboard offset is applied. Settings: dinov2 lp, dinov2_b lp,
and dinov2 lpft at alpha 0.25 / 0.5 / 0.75 / 1.0, each with tuned distances and with frozen distances ("fz").

Needs: data/raw/ (train_data.csv), data/splits.json, features/dinov2.pt and features/dinov2_b.pt,
outputs/lp/{dinov2,dinov2_b}/{final,1,2,3}/seed0.npz from train_head.py, and
outputs/lpft/dinov2/a{25,50,75,100}/{final,1,2,3}/seed0.npz from finetune.py.

Run from the repo root:
    .venv/bin/python experiments/forecast_lpft.py

Supports the report's fine-tuning results (LP-FT vs. frozen ViT-S and ViT-B) and the choice of ViT-B for submission.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

# Repo root on the import path, so the main modules import when run as experiments/<script>.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FEATURES, SPLITS, PI_TEST_SUP, PI_TEST_SUB, N_SUB
from data import labeled_table, sub_to_super
from evaluate import head_path, mock_rounds, round_scores, score_names
from gates import fit_temperature, superclass_probs
from predict import test_outputs, fit_gates, predict_labels
from train_head import rows_of

table = labeled_table()
splits = json.loads(SPLITS.read_text())
sub_all = table["subclass"].to_numpy()
s2s = sub_to_super()
sup_names = score_names("knn")
sub_names = score_names("top2+cknn_rel")
settings = [("dinov2", "lp", None, False), ("dinov2_b", "lp", None, False)]
for alpha in [0.25, 0.5, 0.75, 1.0]:
    for fz in [False, True]:
        settings.append(("dinov2", "lpft", alpha, fz))
for backbone, mode, alpha, fz in settings:
    features = torch.load(FEATURES / f"{backbone}.pt", weights_only=True)
    arrays = np.load(head_path(backbone, mode, alpha, "final", 0))
    z = features["z"].numpy()
    if mode == "lpft" and not fz:
        z = arrays["z"]
    train_rows = rows_of(features, splits["train"])
    val_rows = rows_of(features, splits["val"])
    y_val = sub_all[val_rows]
    logits = arrays["val_logits"].astype(np.float64)
    T = fit_temperature(logits, y_val)
    p_sub = softmax(logits / T, axis=1)
    col_super = s2s[arrays["classes"]]
    val = {"logits": logits, "p_sub": p_sub, "P_sup": superclass_probs(p_sub, col_super), "col_super": col_super}
    val["scores"] = round_scores(val, z[val_rows], z[train_rows], sub_all[train_rows])
    rounds = mock_rounds(backbone, 0, features, table, splits, mode, alpha, fz)
    test = test_outputs(backbone, features, table, splits, mode, alpha, fz)
    g = fit_gates(rounds, sup_names, sub_names, test)
    _, sub_v = predict_labels(val, g, sup_names, sub_names, PI_TEST_SUP, PI_TEST_SUB)
    _, sub_t = predict_labels(test, g, sup_names, sub_names, PI_TEST_SUP, PI_TEST_SUB)
    parts = []
    for c, name in enumerate(["bird", "dog", "reptile"]):
        m = s2s[y_val] == c
        parts.append(f"{name} {np.mean(sub_v[m] == y_val[m]):.1%}")
    seen = np.mean(sub_v == y_val)
    f = np.mean(sub_v == N_SUB)
    novel_share = np.mean(sub_t == N_SUB)
    # Leaderboard mix: 21.3% known-breed images, 78.7% new; predicted-novel share = 0.787 * unseen + 0.213 * f.
    unseen = (novel_share - 0.213 * f) / 0.787
    overall = 0.213 * seen + 0.787 * unseen
    label = f"{backbone} {mode}" + ("" if mode == "lp" else f" a{alpha}" + (" fz" if fz else ""))
    print(f"{label:22s} T {T:.3f} | val seen: {', '.join(parts)}, all {seen:.1%} | test novel sub {novel_share:.1%} | "
          f"raw forecast seen {100 * seen:.1f}, unseen {100 * unseen:.1f}, overall {100 * overall:.1f}")
