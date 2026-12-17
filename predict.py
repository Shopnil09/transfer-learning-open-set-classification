import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

from config import (BACKBONES, FEATURES, RESULTS, SPLITS, SUBMISSIONS, N_SUP, N_SUB, N_TEST,
                    PI_TEST_SUP, PI_TEST_SUB, SUP_SCORES, SUB_SCORES, FT_ALPHAS)
from data import labeled_table, replace_rows, sub_to_super
from evaluate import (round_scores, gate_pile, fit_on_rounds, mock_rounds, score_matrix, score_names,
                      head_path, mode_label, check_setting)
from gates import fit_temperature, superclass_probs, gate_prob, prior_shift, combine
from train_head import rows_of


def test_outputs(backbone: str, features: dict, table: pd.DataFrame, splits: dict, mode: str, alpha: float,
                 frozen_distance: bool) -> dict:
    """The final head's test outputs, calibrated with T fitted on val, plus every familiarity score for the test images."""
    arrays = np.load(head_path(backbone, mode, alpha, "final", 0))
    classes = arrays["classes"]
    # The final head has one column per official subclass, so column k is subclass k and novel is column N_SUB.
    assert np.array_equal(classes, np.arange(N_SUB))
    assert arrays["val_ids"].tolist() == splits["val"]
    assert arrays["test_ids"].tolist() == features["test_ids"]

    val_rows = rows_of(features, splits["val"])
    y_val = table["subclass"].to_numpy()[val_rows]
    T = fit_temperature(arrays["val_logits"].astype(np.float64), y_val)
    logits = arrays["test_logits"].astype(np.float64)
    p_sub = softmax(logits / T, axis=1)
    col_super = sub_to_super()[classes]
    P_sup = superclass_probs(p_sub, col_super)
    d = {"T": T, "logits": logits, "p_sub": p_sub, "P_sup": P_sup, "col_super": col_super}

    z = features["z"].numpy()
    z_test = features["z_test"].numpy()
    if mode == "lpft" and not frozen_distance:
        # The tuned backbone re-described every labeled image (in the features file's order) and every test image.
        assert arrays["ids"].tolist() == features["ids"]
        z = arrays["z"]
        z_test = arrays["z_test"]
    album_rows = rows_of(features, splits["train"])
    # The final head's column k is subclass k, so each album image's subclass is its head column.
    album_cols = table["subclass"].to_numpy()[album_rows]
    d["scores"] = round_scores(d, z_test, z[album_rows], album_cols)
    return d


def estimate_pi(rounds: dict, gate: str, names: list, a: np.ndarray, b: float, S_test: np.ndarray) -> float:
    """Novel share of unlabeled images: the share the unshifted gate flags, corrected by its hit and false-alarm rates."""
    hit_rates = []
    false_alarm_rates = []
    for d in rounds.values():
        pile, is_novel = gate_pile(d["group"], gate)
        S = score_matrix(d["scores"], names)
        flagged = gate_prob(S[pile], a, b, 0.0) > 0.5
        hit_rates.append(flagged[is_novel].mean())
        false_alarm_rates.append(flagged[~is_novel].mean())
    tpr = np.mean(hit_rates)
    fpr = np.mean(false_alarm_rates)
    assert tpr > fpr
    r = np.mean(gate_prob(S_test, a, b, 0.0) > 0.5)
    # Flagged share r = pi * tpr + (1 - pi) * fpr, solved for pi.
    pi = (r - fpr) / (tpr - fpr)
    return float(np.clip(pi, 0.01, 0.99))


def fit_gates(rounds: dict, sup_names: list, sub_names: list, test: dict) -> dict:
    """Both gates fitted on all mock rounds pooled, plus unlabeled estimates of the test's novel shares."""
    fit_on = list(rounds)
    a_sup, b_sup, pi_val_sup = fit_on_rounds(rounds, fit_on, "sup", sup_names)
    a_sub, b_sub, pi_val_sub = fit_on_rounds(rounds, fit_on, "sub", sub_names)
    S_sup = score_matrix(test["scores"], sup_names)
    S_sub = score_matrix(test["scores"], sub_names)
    pi_est_sup = estimate_pi(rounds, "sup", sup_names, a_sup, b_sup, S_sup)
    shift_sup = prior_shift(pi_val_sup, PI_TEST_SUP)
    q_sup = gate_prob(S_sup, a_sup, b_sup, shift_sup)
    # The subclass estimate only counts images the superclass gate keeps as a known animal.
    known_animal = q_sup < 0.5
    pi_est_sub = estimate_pi(rounds, "sub", sub_names, a_sub, b_sub, S_sub[known_animal])
    return {"a_sup": a_sup, "b_sup": b_sup, "pi_val_sup": pi_val_sup, "pi_est_sup": pi_est_sup,
            "a_sub": a_sub, "b_sub": b_sub, "pi_val_sub": pi_val_sub, "pi_est_sub": pi_est_sub}


def predict_labels(test: dict, g: dict, sup_names: list, sub_names: list, pi_sup: float, pi_sub: float) -> tuple:
    """Superclass (0..N_SUP) and subclass (0..N_SUB) labels for every test image, gates shifted to pi_sup and pi_sub."""
    shift_sup = prior_shift(g["pi_val_sup"], pi_sup)
    shift_sub = prior_shift(g["pi_val_sub"], pi_sub)
    S_sup = score_matrix(test["scores"], sup_names)
    S_sub = score_matrix(test["scores"], sub_names)
    q_sup = gate_prob(S_sup, g["a_sup"], g["b_sup"], shift_sup)
    q_sub = gate_prob(S_sub, g["a_sub"], g["b_sub"], shift_sub)
    sup_probs, sub_probs = combine(test["p_sub"], test["P_sup"], q_sup, q_sub)
    sup = sup_probs.argmax(axis=1)
    sub = sub_probs.argmax(axis=1)
    return sup, sub


def image_names(test_ids: list) -> list:
    """Bare file name of each test image, as the leaderboard wants it (0.jpg)."""
    names = []
    for image_id in test_ids:
        names.append(Path(image_id).name)
    return names


def submission_table(test_ids: list, sup: np.ndarray, sub: np.ndarray) -> pd.DataFrame:
    """The leaderboard table: bare image name and both labels, one row per test image."""
    names = image_names(test_ids)
    return pd.DataFrame({"image": names, "superclass_index": sup, "subclass_index": sub})


def copied_superclass(path: Path, test_ids: list) -> np.ndarray:
    """The superclass column of an earlier submission file, checked to list the same test images in the same order."""
    earlier = pd.read_csv(path)
    assert earlier["image"].tolist() == image_names(test_ids)
    return earlier["superclass_index"].to_numpy()


def check_submission(path: Path, s2s: np.ndarray) -> int:
    """Assert the written file matches the leaderboard format; return how many known subclasses sit outside the predicted superclass."""
    table = pd.read_csv(path)
    assert list(table.columns) == ["image", "superclass_index", "subclass_index"]
    assert len(table) == N_TEST
    expected = set()
    for i in range(N_TEST):
        expected.add(f"{i}.jpg")
    assert table["image"].is_unique and set(table["image"]) == expected
    assert table["superclass_index"].between(0, N_SUP).all()
    assert table["subclass_index"].between(0, N_SUB).all()
    novel_sup = table["superclass_index"] == N_SUP
    assert (table.loc[novel_sup, "subclass_index"] == N_SUB).all()
    known = table[table["subclass_index"] < N_SUB]
    sub_super = s2s[known["subclass_index"].to_numpy()]
    return int((sub_super != known["superclass_index"].to_numpy()).sum())


def backbone_labels(backbone: str, sup_names: list, sub_names: list, table: pd.DataFrame, splits: dict,
                    mode: str, alpha: float, frozen_distance: bool) -> tuple:
    """One backbone's full test pipeline: superclass and subclass labels, its fitted gates, its test outputs and the test ids."""
    features = torch.load(FEATURES / f"{backbone}.pt", weights_only=True)
    assert features["ids"] == table["id"].tolist()
    test = test_outputs(backbone, features, table, splits, mode, alpha, frozen_distance)
    rounds = mock_rounds(backbone, 0, features, table, splits, mode, alpha, frozen_distance)
    g = fit_gates(rounds, sup_names, sub_names, test)
    sup, sub = predict_labels(test, g, sup_names, sub_names, PI_TEST_SUP, PI_TEST_SUB)
    return sup, sub, g, test, features["test_ids"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--sup_score", required=True, choices=SUP_SCORES)
    parser.add_argument("--sub_score", required=True, choices=SUB_SCORES)
    parser.add_argument("--sup_backbone", choices=BACKBONES, help="take the superclass column from this backbone's pipeline")
    parser.add_argument("--sup_average", action="store_true", help="with --sup_backbone: average both heads' superclass probabilities, keep its gate")
    parser.add_argument("--mode", choices=["lp", "lpft"], default="lp")
    parser.add_argument("--alpha", type=float, choices=FT_ALPHAS, help="lpft: which WiSE-FT blend to read")
    parser.add_argument("--frozen_distance", action="store_true", help="lpft: distance clues (knn, cknn_rel) from the frozen z")
    parser.add_argument("--sup_from", type=Path, help="copy the superclass column from this earlier submission file")
    args = parser.parse_args()
    assert args.sup_backbone is not None or not args.sup_average
    assert args.sup_from is None or args.sup_backbone is None
    check_setting(args.backbone, args.mode, args.alpha, args.frozen_distance)
    table = labeled_table()
    splits = json.loads(SPLITS.read_text())
    sup_names = score_names(args.sup_score)
    sub_names = score_names(args.sub_score)

    sup, sub, g, test, test_ids = backbone_labels(args.backbone, sup_names, sub_names, table, splits,
                                                  args.mode, args.alpha, args.frozen_distance)
    mode = mode_label(args.mode, args.alpha, args.frozen_distance)
    if args.sup_backbone is not None:
        # The leaderboard scores the two columns separately, so each can come from the backbone that is best at it.
        sup, _, g_sup, test_sup, sup_test_ids = backbone_labels(args.sup_backbone, sup_names, sub_names, table, splits,
                                                                "lp", None, False)
        assert sup_test_ids == test_ids
        for key in ["a_sup", "b_sup", "pi_val_sup", "pi_est_sup"]:
            g[key] = g_sup[key]
        mode = f"{mode}_sup-{args.sup_backbone}"
    if args.sup_average:
        # Bird/dog/reptile from both heads averaged; the "new animal" gate (q_sup) is still the superclass backbone's.
        averaged = dict(test_sup)
        averaged["P_sup"] = (test_sup["P_sup"] + test["P_sup"]) / 2
        sup, _ = predict_labels(averaged, g_sup, sup_names, sub_names, PI_TEST_SUP, PI_TEST_SUB)
        mode = f"{mode}-avg"
    if args.sup_from is not None:
        sup = copied_superclass(args.sup_from, test_ids)
        mode = f"{mode}_sup-copied"
    # A new animal cannot be a known breed; only a superclass column taken from elsewhere can disagree here.
    forced = (sup == N_SUP) & (sub != N_SUB)
    sub[forced] = N_SUB
    SUBMISSIONS.mkdir(exist_ok=True)
    path = SUBMISSIONS / f"{args.backbone}_{mode}_{args.sup_score}_{args.sub_score}.csv"
    submission = submission_table(test_ids, sup, sub)
    submission.to_csv(path, index=False)
    mismatch = check_submission(path, sub_to_super())

    print(f"T {test['T']:.3f} | novel share assumed vs estimated: animals {PI_TEST_SUP} vs {g['pi_est_sup']:.3f}, breeds {PI_TEST_SUB} vs {g['pi_est_sub']:.3f}")
    print(f"predicted novel: superclass {np.mean(sup == N_SUP):.1%}, subclass {np.mean(sub == N_SUB):.1%} "
          f"({forced.sum()} subclass labels set to novel under a novel superclass)")
    print(f"wrote {path.name}: format check passed, {mismatch} known subclasses outside the predicted superclass")

    row = {"backbone": args.backbone, "mode": mode, "sup_score": args.sup_score, "sub_score": args.sub_score,
           "pi_sup": PI_TEST_SUP, "pi_sub": PI_TEST_SUB, "T": test["T"]}
    row.update(g)
    # A gate has one slope per score; a list keeps them in a single CSV cell.
    row["a_sup"] = g["a_sup"].tolist()
    row["a_sub"] = g["a_sub"].tolist()
    row["novel_sup_share"] = np.mean(sup == N_SUP)
    row["novel_sub_share"] = np.mean(sub == N_SUB)
    row["mismatch"] = mismatch
    if args.sup_from is not None:
        # The superclass column was copied, so this pipeline's own superclass gate did not make it.
        for key in ["a_sup", "b_sup", "pi_val_sup", "pi_est_sup"]:
            row[key] = None
        row["sup_from"] = args.sup_from.name
    rows = pd.DataFrame([row])
    replace_rows(RESULTS / "submissions.csv", rows, ["backbone", "mode", "sup_score", "sub_score", "pi_sup", "pi_sub"])


if __name__ == "__main__":
    main()
