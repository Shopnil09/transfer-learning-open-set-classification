import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from config import (BACKBONES, FEATURES, OUTPUTS, RESULTS, SPLITS, ROUNDS, N_AUG,
                    HEAD_LR, HEAD_BATCH, HEAD_EPOCHS, WEIGHT_DECAY)
from data import labeled_table, replace_rows, sub_to_super


def round_ids(splits: dict, round_name: str) -> tuple:
    """A round's (train_ids, eval_ids, known_ids): the final round scores val; a mock round scores all eval groups."""
    if round_name == "final":
        return splits["train"], splits["val"], splits["val"]
    split = splits["rounds"][round_name]
    eval_ids = split["seen"] + split["novel_sub"] + split["novel_super"]
    return split["train_ids"], eval_ids, split["seen"]


def rows_of(features: dict, ids: list) -> np.ndarray:
    """Row of each id in the feature arrays."""
    index = pd.Index(features["ids"])
    rows = index.get_indexer(ids)
    # get_indexer gives -1 for an unknown id, which would silently pick the last row.
    assert (rows >= 0).all()
    return rows


def training_data(features: dict, table: pd.DataFrame, train_ids: list) -> tuple:
    """Augmented z of the training images as (n * N_AUG, D), their head labels, and the head's classes."""
    assert features["ids"] == table["id"].tolist()
    rows = rows_of(features, train_ids)
    y_global = table["subclass"].to_numpy()[rows]
    classes = np.unique(y_global)
    # Head column k stands for global subclass classes[k]; classes is sorted, so searchsorted finds each column.
    y = np.searchsorted(classes, y_global)
    z_aug = features["z_aug"][rows]
    # (n, N_AUG, D) -> (n * N_AUG, D) keeps each image's copies next to each other, so each label repeats in place.
    X = z_aug.reshape(-1, z_aug.shape[-1])
    y = np.repeat(y, N_AUG)
    return X, torch.from_numpy(y), classes


def train(X: torch.Tensor, y: torch.Tensor, K: int, wd: float, seed: int) -> nn.Linear:
    """Linear head trained with logit-adjusted cross-entropy: AdamW, HEAD_EPOCHS epochs of HEAD_BATCH rows."""
    torch.manual_seed(seed)
    head = nn.Linear(X.shape[1], K)
    counts = torch.bincount(y, minlength=K)
    # Logit adjustment: adding log(class share) during training only stops the head favouring big classes.
    log_prior = torch.log(counts / counts.sum())
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=wd)
    for _ in range(HEAD_EPOCHS):
        order = torch.randperm(len(y))
        for start in range(0, len(y), HEAD_BATCH):
            batch = order[start:start + HEAD_BATCH]
            logits = head(X[batch]) + log_prior
            loss = F.cross_entropy(logits, y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head


def check_hidden(split: dict, classes: np.ndarray) -> None:
    """Assert that a mock round's head has no column for a hidden subclass or the hidden superclass."""
    s2s = sub_to_super()
    assert not set(classes.tolist()) & set(split["hidden_sub"])
    assert not (s2s[classes] == split["hidden_super"]).any()


def plain_logits(head: nn.Linear, z: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> np.ndarray:
    """Head output without logit adjustment, the form every later phase uses."""
    with torch.no_grad():
        logits = head((z - mean) / std)
    return logits.numpy()


def known_accuracy(logits: np.ndarray, y_global: np.ndarray, classes: np.ndarray) -> float:
    """Share of images whose top head column is their true subclass; every image must be of a known subclass."""
    columns = np.searchsorted(classes, y_global)
    assert np.array_equal(classes[columns], y_global)
    predicted = logits.argmax(axis=1)
    return float((predicted == columns).mean())


def output_arrays(head: nn.Linear, features: dict, eval_ids: list, round_name: str, mean: torch.Tensor, std: torch.Tensor) -> dict:
    """Plain logits for the images later phases score: val and test in the final round, all eval ids in a mock round."""
    rows = rows_of(features, eval_ids)
    eval_logits = plain_logits(head, features["z"][rows], mean, std)
    ids = np.array(eval_ids)
    if round_name != "final":
        return {"eval_ids": ids, "eval_logits": eval_logits}
    test_ids = np.array(features["test_ids"])
    test_logits = plain_logits(head, features["z_test"], mean, std)
    return {"val_ids": ids, "val_logits": eval_logits, "test_ids": test_ids, "test_logits": test_logits}


def record_val_acc(backbone: str, seed: int, wd: float, acc: float) -> None:
    """Write one row to results/val_acc.csv, replacing an earlier row for the same backbone, seed and wd."""
    row = pd.DataFrame({"backbone": [backbone], "seed": [seed], "wd": [wd], "val_acc": [acc]})
    replace_rows(RESULTS / "val_acc.csv", row, ["backbone", "seed", "wd"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--round", required=True, choices=ROUNDS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--wd", type=float, help="weight decay; defaults to WEIGHT_DECAY[backbone] in config.py")
    args = parser.parse_args()
    wd = args.wd
    if wd is None:
        wd = WEIGHT_DECAY[args.backbone]

    features = torch.load(FEATURES / f"{args.backbone}.pt", weights_only=True)
    table = labeled_table()
    splits = json.loads(SPLITS.read_text())
    train_ids, eval_ids, known_ids = round_ids(splits, args.round)
    X, y, classes = training_data(features, table, train_ids)
    if args.round != "final":
        check_hidden(splits["rounds"][args.round], classes)
    mean = X.mean(0)
    std = X.std(0)
    assert (std > 0).all()
    head = train((X - mean) / std, y, len(classes), wd, args.seed)

    arrays = output_arrays(head, features, eval_ids, args.round, mean, std)
    arrays["classes"] = classes
    arrays["mean"] = mean.numpy()
    arrays["std"] = std.numpy()
    arrays["W"] = head.weight.detach().numpy()
    arrays["b"] = head.bias.detach().numpy()
    path = OUTPUTS / "lp" / args.backbone / args.round / f"seed{args.seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)

    known_rows = rows_of(features, known_ids)
    known_logits = plain_logits(head, features["z"][known_rows], mean, std)
    acc = known_accuracy(known_logits, table["subclass"].to_numpy()[known_rows], classes)
    print(f"{args.backbone} round {args.round} seed {args.seed} wd {wd:g}: {len(classes)} classes, known accuracy {acc:.3f}")
    if args.round == "final":
        record_val_acc(args.backbone, args.seed, wd, acc)


if __name__ == "__main__":
    main()
