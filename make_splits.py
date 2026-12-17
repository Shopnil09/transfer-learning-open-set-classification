import json

import numpy as np
import pandas as pd

from config import SPLITS, N_SUP, N_SUB, VAL_FRAC, HIDE_FRAC
from data import labeled_table, sub_to_super


def val_split(table: pd.DataFrame) -> tuple:
    """Put VAL_FRAC of each subclass in val (seed 0) and the rest in train; return both id lists."""
    groups = table.groupby("subclass")
    # Each subclass gives round(VAL_FRAC * its size) images: 49 -> 10, 102 -> 20.
    val_rows = groups.sample(frac=VAL_FRAC, random_state=0)
    is_val = table["id"].isin(val_rows["id"])
    train = table[~is_val]
    val = table[is_val]
    assert train["subclass"].nunique() == N_SUB
    assert val["subclass"].nunique() == N_SUB
    train_ids = train["id"].tolist()
    val_ids = val["id"].tolist()
    return train_ids, val_ids


def hide_subclasses(s2s: np.ndarray, hidden_super: int, seed: int) -> list:
    """Pick HIDE_FRAC of the subclasses of each known superclass to hide, at least 1 each."""
    rng = np.random.default_rng(seed)
    hidden = []
    for c in range(N_SUP):
        if c == hidden_super:
            continue
        subs = np.flatnonzero(s2s == c)
        n = round(HIDE_FRAC * len(subs))
        n = max(1, n)
        picked = rng.choice(subs, size=n, replace=False)
        picked = np.sort(picked)
        hidden.extend(picked.tolist())
    return hidden


def round_split(table: pd.DataFrame, val_ids: list, s2s: np.ndarray, r: int) -> dict:
    """Round r: hide superclass r - 1 and some subclasses of the others, then group the ids."""
    hidden_super = r - 1
    hidden_sub = hide_subclasses(s2s, hidden_super, seed=r)
    in_val = table["id"].isin(val_ids)
    in_hidden_super = table["superclass"] == hidden_super
    in_hidden_sub = table["subclass"].isin(hidden_sub)
    known = ~in_hidden_super & ~in_hidden_sub
    split = {"hidden_super": hidden_super, "hidden_sub": hidden_sub}
    split["train_ids"] = table.loc[known & ~in_val, "id"].tolist()
    split["seen"] = table.loc[known & in_val, "id"].tolist()
    split["novel_sub"] = table.loc[in_hidden_sub, "id"].tolist()
    split["novel_super"] = table.loc[in_hidden_super, "id"].tolist()
    return split


def check(table: pd.DataFrame, splits: dict) -> None:
    """Assert the split rules: train and val apart; each round's train ids hold no eval image or hidden class."""
    train = set(splits["train"])
    val = set(splits["val"])
    assert not train & val
    for split in splits["rounds"].values():
        seen = set(split["seen"])
        novel_sub = set(split["novel_sub"])
        novel_super = set(split["novel_super"])
        eval_ids = seen | novel_sub | novel_super
        # The three groups share no image exactly when their sizes add up to the size of their union.
        assert len(eval_ids) == len(seen) + len(novel_sub) + len(novel_super)
        train_r = set(split["train_ids"])
        assert not train_r & eval_ids
        assert len(train_r | eval_ids) == len(table)
        in_train_r = table["id"].isin(train_r)
        rows = table[in_train_r]
        assert not (rows["superclass"] == split["hidden_super"]).any()
        assert not rows["subclass"].isin(split["hidden_sub"]).any()


def count_table(splits: dict) -> pd.DataFrame:
    """Image count per round and group."""
    rows = []
    for r, split in splits["rounds"].items():
        row = {"round": r, "hidden_super": split["hidden_super"], "hidden_sub": split["hidden_sub"]}
        for group in ["train_ids", "seen", "novel_sub", "novel_super"]:
            row[group] = len(split[group])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    table = labeled_table()
    s2s = sub_to_super()
    train_ids, val_ids = val_split(table)
    splits = {"train": train_ids, "val": val_ids, "rounds": {}}
    for r in range(1, N_SUP + 1):
        splits["rounds"][str(r)] = round_split(table, val_ids, s2s, r)
    check(table, splits)
    text = json.dumps(splits)
    SPLITS.write_text(text)
    print(f"train {len(train_ids)}  val {len(val_ids)}")
    counts = count_table(splits)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
