"""Leave-three-out rounds, step 1 of 2: compute the superclass clues and save them to outputs/leave_three_out/clues.npz.

What it does: builds four groups of images and, for each, the ViT-S distance clues (knn5, mean of the top 50,
best superclass prototype) and the superclass probabilities of a ViT-S head and a ViT-B head:
  nb  new subclasses: 29 leave-three-out rounds; round j hides the j-th subclass of each superclass (shuffled with
      seed 0) and trains seed-0 ViT-S and ViT-B heads in memory without them;
  na  new animals: the hidden superclass of mock rounds 1-3, with those rounds' saved seed-0 heads;
  kb  known subclasses: the val images, with the final seed-0 heads;
  te  the real test images, with the final seed-0 heads.
leave_three_out_analyze.py reads the file.

Needs: data/raw/ (train_data.csv), data/splits.json, features/dinov2.pt and features/dinov2_b.pt, and
outputs/lp/{dinov2,dinov2_b}/{final,1,2,3}/seed0.npz from train_head.py. Takes about a minute and a half on a laptop CPU.

Run from the repo root:
    .venv/bin/python experiments/leave_three_out_build.py

Supports the report's superclass error analysis (the 29 leave-three-out rounds) and the v5 final entry.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

# Repo root on the import path, so the main modules import when run as experiments/<script>.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FEATURES, OUTPUTS, SPLITS, KNN_K, N_SUP
from data import labeled_table, sub_to_super
from gates import unit_rows, fit_temperature, superclass_probs
from train_head import training_data, train, plain_logits, rows_of

OUT = OUTPUTS / "leave_three_out" / "clues.npz"
table = labeled_table()
splits = json.loads(SPLITS.read_text())
s2s = sub_to_super()
sub_all = table["subclass"].to_numpy()
sup_all = table["superclass"].to_numpy()
ids = table["id"].tolist()
feat = {}
for key, name in [("S", "dinov2"), ("B", "dinov2_b")]:
    feat[key] = torch.load(FEATURES / f"{name}.pt", weights_only=True)
    assert feat[key]["ids"] == ids
zS = feat["S"]["z"].numpy()
train_rows = rows_of(feat["S"], splits["train"])
val_rows = rows_of(feat["S"], splits["val"])
is_train = np.zeros(len(ids), bool)
is_train[train_rows] = True


def clues(zq: np.ndarray, album_rows: np.ndarray) -> dict:
    """ViT-S distance clues of the query rows zq against the album: knn5, mean of the top 50, best superclass prototype."""
    q = unit_rows(zq)
    album = unit_rows(zS[album_rows])
    sim = q @ album.T
    parted = np.partition(sim, -50, axis=1)
    top50 = parted[:, -50:]
    knn5 = np.partition(sim, -KNN_K, axis=1)[:, -KNN_K]
    album_sup = sup_all[album_rows]
    proto_sims = []
    for c in np.unique(album_sup):
        proto = album[album_sup == c].mean(axis=0)
        proto = proto / np.linalg.norm(proto)
        proto_sims.append(q @ proto)
    return {"knn5": knn5, "knn50": top50.mean(axis=1), "proto": np.max(np.stack(proto_sims), axis=0)}


def head_psup(key: str, train_ids: list, query_rows: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Train a seed-0 head on train_ids in memory, fit T on fit_rows (known classes), return P_sup of the query rows."""
    f = feat[key]
    X, y, classes = training_data(f, table, train_ids)
    mean = X.mean(0)
    std = X.std(0)
    head = train((X - mean) / std, y, len(classes), 1e-2, 0)
    logits_fit = plain_logits(head, f["z"][fit_rows], mean, std).astype(np.float64)
    cols = np.searchsorted(classes, sub_all[fit_rows])
    assert np.array_equal(classes[cols], sub_all[fit_rows])
    T = fit_temperature(logits_fit, cols)
    logits_q = plain_logits(head, f["z"][query_rows], mean, std).astype(np.float64)
    p = softmax(logits_q / T, axis=1)
    return superclass_probs(p, s2s[classes])


def saved_psup(name: str, round_name: str, logits_key: str, part: slice, fit_y: np.ndarray, fit_part: slice) -> np.ndarray:
    """P_sup from a saved head's logits, T fitted on the known-class part."""
    arrays = np.load(OUTPUTS / "lp" / name / round_name / "seed0.npz")
    classes = arrays["classes"]
    logits = arrays[logits_key].astype(np.float64)
    cols = np.searchsorted(classes, fit_y)
    T = fit_temperature(logits[fit_part], cols)
    p = softmax(logits / T, axis=1)
    return superclass_probs(p, s2s[classes])[part]


groups = {}
start = time.time()
# New breeds: 29 leave-3-breeds-out rounds; round j hides the j-th breed of each superclass.
rng = np.random.default_rng(0)
order = []
for c in range(N_SUP):
    order.append(rng.permutation(np.flatnonzero(s2s == c)))
parts = {"knn5": [], "knn50": [], "proto": [], "P_S": [], "P_B": [], "sup": [], "fold": []}
for j in range(29):
    hidden = [order[0][j], order[1][j], order[2][j]]
    is_hidden = np.isin(sub_all, hidden)
    album_rows = np.flatnonzero(~is_hidden & is_train)
    query_rows = np.flatnonzero(is_hidden)
    fit_rows = np.flatnonzero(~is_hidden & ~is_train)
    train_ids = []
    for r in album_rows:
        train_ids.append(ids[r])
    c = clues(zS[query_rows], album_rows)
    for k in ["knn5", "knn50", "proto"]:
        parts[k].append(c[k])
    parts["P_S"].append(head_psup("S", train_ids, query_rows, fit_rows))
    parts["P_B"].append(head_psup("B", train_ids, query_rows, fit_rows))
    parts["sup"].append(sup_all[query_rows])
    parts["fold"].append(np.full(len(query_rows), j))
for k, v in parts.items():
    groups[f"nb_{k}"] = np.concatenate(v)
print(f"new-breed rounds done in {time.time() - start:.0f} s, {len(groups['nb_sup'])} images")

# New animals: the hidden superclass of mock rounds 1-3, with those rounds' saved heads and albums.
parts = {"knn5": [], "knn50": [], "proto": [], "P_S": [], "P_B": [], "fold": []}
for r, split in splits["rounds"].items():
    n_seen = len(split["seen"])
    n_sub = len(split["novel_sub"])
    rows = rows_of(feat["S"], split["novel_super"])
    album_rows = rows_of(feat["S"], split["train_ids"])
    c = clues(zS[rows], album_rows)
    for k in ["knn5", "knn50", "proto"]:
        parts[k].append(c[k])
    fit_y = sub_all[rows_of(feat["S"], split["seen"])]
    part = slice(n_seen + n_sub, None)
    parts["P_S"].append(saved_psup("dinov2", r, "eval_logits", part, fit_y, slice(0, n_seen)))
    parts["P_B"].append(saved_psup("dinov2_b", r, "eval_logits", part, fit_y, slice(0, n_seen)))
    parts["fold"].append(np.full(len(rows), int(r)))
for k, v in parts.items():
    groups[f"na_{k}"] = np.concatenate(v)

# Known breeds (val) and the real test, with the final heads and the full train album.
c = clues(zS[val_rows], train_rows)
for k in ["knn5", "knn50", "proto"]:
    groups[f"kb_{k}"] = c[k]
y_val = sub_all[val_rows]
groups["kb_P_S"] = saved_psup("dinov2", "final", "val_logits", slice(None), y_val, slice(None))
groups["kb_P_B"] = saved_psup("dinov2_b", "final", "val_logits", slice(None), y_val, slice(None))
groups["kb_sup"] = sup_all[val_rows]
c = clues(feat["S"]["z_test"].numpy(), train_rows)
for k in ["knn5", "knn50", "proto"]:
    groups[f"te_{k}"] = c[k]
for key, name in [("S", "dinov2"), ("B", "dinov2_b")]:
    arrays = np.load(OUTPUTS / "lp" / name / "final" / "seed0.npz")
    T = fit_temperature(arrays["val_logits"].astype(np.float64), y_val)
    p = softmax(arrays["test_logits"].astype(np.float64) / T, axis=1)
    groups[f"te_P_{key}"] = superclass_probs(p, s2s[arrays["classes"]])
OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez(OUT, **groups)
print(f"saved {OUT.name}: " + ", ".join(f"{k} {v.shape}" for k, v in groups.items() if k.endswith("knn5")))
