from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from config import RAW, IMG_SIZE, N_SUP, N_SUB


def labeled_table() -> pd.DataFrame:
    """One row per training image: id (path under data/raw), superclass, subclass."""
    csv = pd.read_csv(RAW / "train_data.csv")
    table = pd.DataFrame()
    table["id"] = "train_images/" + csv["image"]
    table["superclass"] = csv["superclass_index"]
    table["subclass"] = csv["subclass_index"]
    assert table["superclass"].between(0, N_SUP - 1).all()
    assert table["subclass"].between(0, N_SUB - 1).all()
    return table


def sub_to_super() -> np.ndarray:
    """Superclass of each subclass, as an array of length N_SUB."""
    table = labeled_table()
    pairs = table[["subclass", "superclass"]]
    pairs = pairs.drop_duplicates()
    pairs = pairs.sort_values("subclass")
    # A subclass listed under two superclasses would appear twice and break this.
    assert np.array_equal(pairs["subclass"], np.arange(N_SUB))
    return pairs["superclass"].to_numpy()


def test_table() -> pd.DataFrame:
    """Id of every test image, in numeric order."""
    folder = RAW / "test_images"
    # Sort by the number in the file name, so 2.jpg comes before 10.jpg.
    paths = sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))
    ids = []
    for path in paths:
        ids.append(f"test_images/{path.name}")
    return pd.DataFrame({"id": ids})


def replace_rows(path: Path, new: pd.DataFrame, keys: list) -> None:
    """Write new rows to a csv, first dropping earlier rows that match a new row on every key column."""
    if path.exists():
        old = pd.read_csv(path)
        old_keys = old[keys].astype(str).agg("|".join, axis=1)
        new_keys = new[keys].astype(str).agg("|".join, axis=1)
        kept = old[~old_keys.isin(new_keys)]
        new = pd.concat([kept, new])
    new.to_csv(path, index=False)


def clean_transform(mean: tuple, std: tuple) -> T.Compose:
    """Upscale to IMG_SIZE with bicubic interpolation, then scale to [0, 1] and normalize."""
    resize = T.Resize(IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC)
    to_tensor = T.ToTensor()
    normalize = T.Normalize(mean, std)
    return T.Compose([resize, to_tensor, normalize])


def aug_transform(mean: tuple, std: tuple) -> T.Compose:
    """Random crop of 70-100% of the area, resized to IMG_SIZE in one bicubic step, random flip."""
    crop = T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), interpolation=T.InterpolationMode.BICUBIC)
    flip = T.RandomHorizontalFlip()
    to_tensor = T.ToTensor()
    normalize = T.Normalize(mean, std)
    return T.Compose([crop, flip, to_tensor, normalize])


class ImageDataset(Dataset):
    def __init__(self, ids: list, transform: T.Compose):
        # list() so ids[i] is the i-th id even when given a pandas Series with a gappy index.
        self.ids = list(ids)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> torch.Tensor:
        """Image i after the transform, shape (3, IMG_SIZE, IMG_SIZE)."""
        with Image.open(RAW / self.ids[i]) as image:
            return self.transform(image)
