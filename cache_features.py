import argparse
import json

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

from backbones import load_backbone, pick_device
from config import BACKBONES, BATCH, FEATURES, N_AUG, SPLITS
from data import ImageDataset, aug_transform, clean_transform, labeled_table, test_table


def extract(model: torch.nn.Module, ids: list, transform: T.Compose, device: str) -> torch.Tensor:
    """Features of the images in ids, in the same order, as a float32 (n, D) CPU tensor; model must be on device."""
    dataset = ImageDataset(ids, transform)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False)
    batches = []
    with torch.no_grad(), torch.autocast(device_type=device):
        for x in loader:
            x = x.to(device)
            z = model(x)
            batches.append(z.float().cpu())
    return torch.cat(batches)


def val_nn_accuracy(table: pd.DataFrame, z: torch.Tensor) -> float:
    """1-nearest-neighbour subclass accuracy on val, with the train split's clean z as the album."""
    splits = json.loads(SPLITS.read_text())
    assert not set(splits["train"]) & set(splits["val"])
    index = pd.Index(table["id"])
    album_rows = index.get_indexer(splits["train"])
    query_rows = index.get_indexer(splits["val"])
    # get_indexer gives -1 for an unknown id, which would silently pick the last row.
    assert (album_rows >= 0).all() and (query_rows >= 0).all()
    labels = torch.tensor(table["subclass"].to_numpy())
    z_unit = F.normalize(z, dim=1)
    sim = z_unit[query_rows] @ z_unit[album_rows].T
    nearest = sim.argmax(dim=1)
    album_labels = labels[album_rows]
    predicted = album_labels[nearest]
    correct = predicted == labels[query_rows]
    return correct.float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    args = parser.parse_args()
    device = pick_device()
    model, dim, mean, std = load_backbone(args.backbone)
    model.to(device)
    clean = clean_transform(mean, std)
    aug = aug_transform(mean, std)
    table = labeled_table()
    ids = table["id"].tolist()
    test_ids = test_table()["id"].tolist()

    z = extract(model, ids, clean, device)
    passes = []
    for j in range(N_AUG):
        # Pass j draws its crops and flips from seed j, so every backbone sees the same augmented images.
        torch.manual_seed(j)
        passes.append(extract(model, ids, aug, device))
    z_aug = torch.stack(passes, dim=1)
    z_test = extract(model, test_ids, clean, device)
    assert z.shape == (len(ids), dim)
    assert z_aug.shape == (len(ids), N_AUG, dim)
    assert z_test.shape == (len(test_ids), dim)
    assert torch.isfinite(z).all() and torch.isfinite(z_aug).all() and torch.isfinite(z_test).all()

    features = {"ids": ids, "z": z, "z_aug": z_aug, "test_ids": test_ids, "z_test": z_test}
    torch.save(features, FEATURES / f"{args.backbone}.pt")
    acc = val_nn_accuracy(table, z)
    print(f"{args.backbone}: dim {dim}, 1-NN val subclass accuracy {acc:.3f}")


if __name__ == "__main__":
    main()
