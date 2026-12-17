import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from config import (BACKBONES, FEATURES, OUTPUTS, RESULTS, SPLITS, N_SUP, N_SUB, KNN_KS, KNN_K, MIX,
                    PI_TEST_SUP, PI_TEST_SUB, SUP_SCORES, SUB_SCORES, LP_SEEDS, FT_ALPHAS, FT_SEEDS)
from data import labeled_table, replace_rows, sub_to_super
from finetune import blend_path
from gates import (fit_temperature, superclass_probs, msp, top2, energy, knn, class_knn, class_spread,
                   within, stretch, fit_gate, prior_shift, gate_prob, combine, unit_rows)
from train_head import rows_of


def head_path(backbone: str, mode: str, alpha: float, round_name: str, seed: int) -> Path:
    """Saved head outputs of one round and seed: the linear probe's, or the LP-FT blend with this alpha."""
    if mode == "lp":
        return OUTPUTS / "lp" / backbone / round_name / f"seed{seed}.npz"
    return blend_path(alpha, round_name, seed)


def check_setting(backbone: str, mode: str, alpha: float, frozen_distance: bool) -> None:
    """Assert the options name a setting that exists: LP-FT only for dinov2 and with an alpha; lp has neither."""
    if mode == "lpft":
        assert backbone == "dinov2" and alpha is not None
    else:
        assert alpha is None and not frozen_distance


def mode_label(mode: str, alpha: float, frozen_distance: bool) -> str:
    """A setting's name in the results files: lp, or lpft_aALPHA plus _fz when the distance clues use frozen z."""
    if mode == "lp":
        return "lp"
    label = f"lpft_a{round(alpha * 100)}"
    if frozen_distance:
        label = label + "_fz"
    return label


def load_round(arrays: dict, round_name: str, features: dict, table: pd.DataFrame, splits: dict) -> dict:
    """One mock round's head outputs and truth: logits, group of each eval image, true labels, T, p_sub, P_sup."""
    split = splits["rounds"][round_name]
    eval_ids = arrays["eval_ids"].tolist()
    assert eval_ids == split["seen"] + split["novel_sub"] + split["novel_super"]
    sizes = [len(split["seen"]), len(split["novel_sub"]), len(split["novel_super"])]
    group = np.repeat(["seen", "novel_sub", "novel_super"], sizes)
    is_seen = group == "seen"

    rows = rows_of(features, eval_ids)
    classes = arrays["classes"]
    K = len(classes)
    sub_true = table["subclass"].to_numpy()[rows]
    sup_true = table["superclass"].to_numpy()[rows]
    # Superclass column: the real superclass, or N_SUP (novel) for images of the hidden superclass.
    y_sup = np.where(group == "novel_super", N_SUP, sup_true)
    # Subclass column: the head column of a seen image's subclass, or K (novel) for every hidden image.
    y_sub = np.full(len(eval_ids), K)
    y_sub[is_seen] = np.searchsorted(classes, sub_true[is_seen])
    assert np.array_equal(classes[y_sub[is_seen]], sub_true[is_seen])

    logits = arrays["eval_logits"].astype(np.float64)
    T = fit_temperature(logits[is_seen], y_sub[is_seen])
    p_sub = softmax(logits / T, axis=1)
    col_super = sub_to_super()[classes]
    P_sup = superclass_probs(p_sub, col_super)
    return {"rows": rows, "group": group, "logits": logits, "T": T, "p_sub": p_sub, "P_sup": P_sup,
            "col_super": col_super, "classes": classes, "y_sup": y_sup, "y_sub": y_sub, "K": K}


def round_scores(d: dict, z_query: np.ndarray, z_album: np.ndarray, album_cols: np.ndarray) -> dict:
    """Every familiarity score for each scored image (higher = more familiar); album_cols is each album image's head column."""
    scores = {}
    guess = d["p_sub"].argmax(axis=1)
    K = d["p_sub"].shape[1]
    spread = class_spread(z_album, album_cols, K, KNN_K)
    scores["cknn"] = class_knn(z_query, z_album, album_cols, guess, KNN_K)
    # Measured against how close the guessed class's own album images usually are to each other.
    scores["cknn_rel"] = scores["cknn"] - spread[guess]
    # Scores bounded in [0, 1] crowd near 1; stretching them lets a gate's S-curve fit the top end.
    scores["msp_sup"] = stretch(msp(d["P_sup"]))
    scores["msp_sub"] = stretch(msp(d["p_sub"]))
    scores["top2"] = stretch(top2(d["p_sub"]))
    scores["energy"] = energy(d["logits"])
    scores["within"] = stretch(within(d["p_sub"], d["P_sup"], d["col_super"]))
    for k in KNN_KS:
        scores[f"knn{k}"] = knn(z_query, z_album, k)
    return scores


def mock_rounds(backbone: str, seed: int, features: dict, table: pd.DataFrame, splits: dict,
                mode: str, alpha: float, frozen_distance: bool) -> dict:
    """The three mock rounds of one seed: head outputs, truth and scores, with each round's train ids as album."""
    sub_all = table["subclass"].to_numpy()
    rounds = {}
    for r in splits["rounds"]:
        arrays = np.load(head_path(backbone, mode, alpha, r, seed))
        d = load_round(arrays, r, features, table, splits)
        z = features["z"].numpy()
        if mode == "lpft" and not frozen_distance:
            # The round's own tuned backbone re-described every labeled image, in the features file's order.
            assert arrays["ids"].tolist() == features["ids"]
            z = arrays["z"]
        album_rows = rows_of(features, splits["rounds"][r]["train_ids"])
        assert not set(album_rows.tolist()) & set(d["rows"].tolist())
        album_sub = sub_all[album_rows]
        album_cols = np.searchsorted(d["classes"], album_sub)
        assert np.array_equal(d["classes"][album_cols], album_sub)
        d["scores"] = round_scores(d, z[d["rows"]], z[album_rows], album_cols)
        rounds[r] = d
    return rounds


def gate_aurocs(scores: dict, group: np.ndarray) -> list:
    """AUROC of every score at each gate: how well low scores pick out that gate's novel images."""
    sup_novel = group == "novel_super"
    sub_pile = group != "novel_super"
    sub_novel = group[sub_pile] == "novel_sub"
    rows = []
    for name, s in scores.items():
        # roc_auc_score treats higher values as "more novel", so the familiarity score is negated.
        rows.append({"gate": "sup", "score": name, "auroc": roc_auc_score(sup_novel, -s)})
        rows.append({"gate": "sub", "score": name, "auroc": roc_auc_score(sub_novel, -s[sub_pile])})
    return rows


def gate_pile(group: np.ndarray, gate: str) -> tuple:
    """A gate's fitting pile (mask over eval images) and which pile images are novel."""
    if gate == "sup":
        return np.ones(len(group), bool), group == "novel_super"
    pile = group != "novel_super"
    return pile, group[pile] == "novel_sub"


def score_matrix(scores: dict, names: list) -> np.ndarray:
    """The named scores side by side: one row per image, one column per score."""
    columns = []
    for name in names:
        columns.append(scores[name])
    return np.column_stack(columns)


def fit_on_rounds(rounds: dict, fit_on: list, gate: str, names: list) -> tuple:
    """Fit a gate's (a, b) on the named scores of the rounds in fit_on, each round weighted equally; also return pi_val."""
    S_parts, novel_parts, w_parts = [], [], []
    for r in fit_on:
        d = rounds[r]
        pile, is_novel = gate_pile(d["group"], gate)
        S = score_matrix(d["scores"], names)
        S_parts.append(S[pile])
        novel_parts.append(is_novel)
        # Each round's pile gets the same total weight, whatever its size.
        w_parts.append(np.full(pile.sum(), 1 / pile.sum()))
    S = np.concatenate(S_parts)
    is_novel = np.concatenate(novel_parts)
    w = np.concatenate(w_parts)
    w = w / w.mean()
    a, b = fit_gate(S, is_novel, w)
    pi_val = float(np.average(is_novel, weights=w))
    return a, b, pi_val


def weighted_metrics(sup_probs: np.ndarray, sub_probs: np.ndarray, d: dict) -> dict:
    """Accuracy (overall, seen, unseen) and cross-entropy at both levels, with images weighted to the test mix."""
    group = d["group"]
    w = np.zeros(len(group))
    for name, share in MIX.items():
        in_group = group == name
        w[in_group] = share / in_group.sum()
    rows = np.arange(len(group))
    sup_ok = sup_probs.argmax(axis=1) == d["y_sup"]
    sub_ok = sub_probs.argmax(axis=1) == d["y_sub"]
    sup_ce = -np.log(sup_probs[rows, d["y_sup"]])
    sub_ce = -np.log(sub_probs[rows, d["y_sub"]])
    # Leaderboard groups: superclass seen = known superclass; subclass seen = known subclass.
    sup_seen = group != "novel_super"
    sub_seen = group == "seen"
    m = {}
    m["sup_acc"] = np.average(sup_ok, weights=w)
    m["sup_acc_seen"] = np.average(sup_ok[sup_seen], weights=w[sup_seen])
    m["sup_acc_unseen"] = np.average(sup_ok[~sup_seen], weights=w[~sup_seen])
    m["sub_acc"] = np.average(sub_ok, weights=w)
    m["sub_acc_seen"] = np.average(sub_ok[sub_seen], weights=w[sub_seen])
    m["sub_acc_unseen"] = np.average(sub_ok[~sub_seen], weights=w[~sub_seen])
    m["sup_ce"] = np.average(sup_ce, weights=w)
    m["sub_ce"] = np.average(sub_ce, weights=w)
    return m


def evaluate_pair(rounds: dict, r: str, sup_names: list, sub_names: list) -> dict:
    """Metrics for round r with the named superclass and subclass gate scores, gates cross-fitted on the other rounds."""
    d = rounds[r]
    others = []
    for other in rounds:
        if other != r:
            others.append(other)
    a_sup, b_sup, pi_sup = fit_on_rounds(rounds, others, "sup", sup_names)
    a_sub, b_sub, pi_sub = fit_on_rounds(rounds, others, "sub", sub_names)
    shift_sup = prior_shift(pi_sup, PI_TEST_SUP)
    shift_sub = prior_shift(pi_sub, PI_TEST_SUB)
    S_sup = score_matrix(d["scores"], sup_names)
    S_sub = score_matrix(d["scores"], sub_names)
    q_sup = gate_prob(S_sup, a_sup, b_sup, shift_sup)
    q_sub = gate_prob(S_sub, a_sub, b_sub, shift_sub)
    sup_probs, sub_probs = combine(d["p_sub"], d["P_sup"], q_sup, q_sub)
    return weighted_metrics(sup_probs, sub_probs, d)


def score_names(spec: str) -> list:
    """Keys in round_scores for a gate spec such as "msp_sub+knn"; "knn" means knn with the chosen k."""
    names = []
    for name in spec.split("+"):
        if name == "knn":
            name = f"knn{KNN_K}"
        names.append(name)
    return names


def evaluate_backbone(backbone: str, table: pd.DataFrame, splits: dict, mode: str, alpha: float,
                      frozen_distance: bool) -> tuple:
    """Metric rows (every seed, mock round and score pair) and AUROC rows for one backbone and setting."""
    features = torch.load(FEATURES / f"{backbone}.pt", weights_only=True)
    assert features["ids"] == table["id"].tolist()
    label = mode_label(mode, alpha, frozen_distance)
    seeds = LP_SEEDS
    if mode == "lpft":
        seeds = FT_SEEDS
    metric_rows = []
    auroc_rows = []
    for seed in seeds:
        rounds = mock_rounds(backbone, seed, features, table, splits, mode, alpha, frozen_distance)
        for r, d in rounds.items():
            for row in gate_aurocs(d["scores"], d["group"]):
                row.update({"backbone": backbone, "mode": label, "seed": seed, "round": r})
                auroc_rows.append(row)
        for r in rounds:
            for sup in SUP_SCORES:
                for sub in SUB_SCORES:
                    row = {"backbone": backbone, "mode": label, "seed": seed, "round": r, "sup_score": sup, "sub_score": sub}
                    sup_names = score_names(sup)
                    sub_names = score_names(sub)
                    metrics = evaluate_pair(rounds, r, sup_names, sub_names)
                    row.update(metrics)
                    metric_rows.append(row)
    return pd.DataFrame(metric_rows), pd.DataFrame(auroc_rows)


def feature_drift(z_frozen: np.ndarray, z_tuned: np.ndarray) -> float:
    """Mean cosine similarity between each image's frozen and tuned z: 1.0 means fine-tuning left the features unchanged."""
    a = unit_rows(z_frozen)
    b = unit_rows(z_tuned)
    cosines = (a * b).sum(axis=1)
    return float(cosines.mean())


def final_check(alpha: float, table: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Per LP-FT seed: val accuracy of the lp and LP-FT final heads, and feature drift on the test images."""
    features = torch.load(FEATURES / "dinov2.pt", weights_only=True)
    val_rows = rows_of(features, splits["val"])
    y_val = table["subclass"].to_numpy()[val_rows]
    rows = []
    for seed in FT_SEEDS:
        lp = np.load(head_path("dinov2", "lp", None, "final", seed))
        ft = np.load(head_path("dinov2", "lpft", alpha, "final", seed))
        # Final heads have one column per official subclass, so a head's argmax is the subclass itself.
        assert np.array_equal(lp["classes"], np.arange(N_SUB)) and np.array_equal(ft["classes"], np.arange(N_SUB))
        assert lp["val_ids"].tolist() == splits["val"] and ft["val_ids"].tolist() == splits["val"]
        assert ft["test_ids"].tolist() == features["test_ids"]
        lp_guess = lp["val_logits"].argmax(axis=1)
        ft_guess = ft["val_logits"].argmax(axis=1)
        drift = feature_drift(features["z_test"].numpy(), ft["z_test"])
        rows.append({"alpha": alpha, "seed": seed, "val_acc_lp": np.mean(lp_guess == y_val),
                     "val_acc_lpft": np.mean(ft_guess == y_val), "drift_test": drift})
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame, aurocs: pd.DataFrame) -> None:
    """Print mean AUROC per score and gate, then the top 3 score pairs by mean sup_ce + sub_ce."""
    auroc = aurocs.pivot_table(index="score", columns="gate", values="auroc", aggfunc="mean")
    auroc = auroc.round(3)
    print(auroc.to_string())
    numbers = metrics.drop(columns=["backbone", "mode", "seed", "round"])
    means = numbers.groupby(["sup_score", "sub_score"]).mean()
    means["ce_sum"] = means["sup_ce"] + means["sub_ce"]
    top = means.sort_values("ce_sum").head(3)
    top = top.round(3)
    print(top.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--mode", choices=["lp", "lpft"], default="lp")
    parser.add_argument("--alpha", type=float, choices=FT_ALPHAS, help="lpft: which WiSE-FT blend to read")
    parser.add_argument("--frozen_distance", action="store_true", help="lpft: distance clues (knn, cknn_rel) from the frozen z")
    args = parser.parse_args()
    check_setting(args.backbone, args.mode, args.alpha, args.frozen_distance)
    table = labeled_table()
    splits = json.loads(SPLITS.read_text())
    metrics, aurocs = evaluate_backbone(args.backbone, table, splits, args.mode, args.alpha, args.frozen_distance)
    replace_rows(RESULTS / "metrics.csv", metrics, ["backbone", "mode"])
    replace_rows(RESULTS / "auroc.csv", aurocs, ["backbone", "mode"])
    label = mode_label(args.mode, args.alpha, args.frozen_distance)
    seeds = metrics["seed"].unique()
    print(f"{args.backbone} {label}: mean over seeds {seeds.tolist()} and mock rounds")
    summarize(metrics, aurocs)
    if args.mode == "lpft":
        check = final_check(args.alpha, table, splits)
        replace_rows(RESULTS / "lpft.csv", check, ["alpha"])
        print(check.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
