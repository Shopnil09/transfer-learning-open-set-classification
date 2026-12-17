import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from backbones import load_backbone, pick_device
from cache_features import extract
from config import (OUTPUTS, ROOT, ROUNDS, SPLITS, FROZEN_BLOCKS, FT_BACKBONE_LR, FT_HEAD_LR, FT_WEIGHT_DECAY,
                    FT_EPOCHS, FT_BATCH, FT_ALPHAS)
from data import ImageDataset, aug_transform, clean_transform, labeled_table
from train_head import check_hidden, plain_logits, round_ids, rows_of


class Tuned(nn.Module):
    def __init__(self, backbone: nn.Module, mean: np.ndarray, std: np.ndarray, W: np.ndarray, b: np.ndarray):
        super().__init__()
        self.backbone = backbone
        # The lp head was trained on standardized z, so the same fixed mean and std sit between backbone and head.
        self.register_buffer("mean", torch.from_numpy(mean))
        self.register_buffer("std", torch.from_numpy(std))
        self.head = nn.Linear(W.shape[1], W.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(W))
            self.head.bias.copy_(torch.from_numpy(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Plain logits (no logit adjustment) for a batch of images."""
        z = self.backbone(x)
        return self.head((z - self.mean) / self.std)


def build_tuned(round_name: str, seed: int) -> tuple:
    """The dinov2 backbone with the lp head of this round and seed on top (the LP-FT start), its lp arrays, and the image mean and std."""
    backbone, dim, img_mean, img_std = load_backbone("dinov2")
    arrays = np.load(OUTPUTS / "lp" / "dinov2" / round_name / f"seed{seed}.npz")
    assert arrays["W"].shape == (len(arrays["classes"]), dim)
    tuned = Tuned(backbone, arrays["mean"], arrays["std"], arrays["W"], arrays["b"])
    return tuned, arrays, img_mean, img_std


def freeze_lower_half(backbone: nn.Module) -> None:
    """Stop gradients for the patch embedding, the cls token, the position embedding and the first FROZEN_BLOCKS blocks."""
    frozen = [backbone.patch_embed]
    for block in backbone.blocks[:FROZEN_BLOCKS]:
        frozen.append(block)
    for module in frozen:
        for p in module.parameters():
            p.requires_grad = False
    for p in [backbone.cls_token, backbone.pos_embed, backbone.mask_token]:
        p.requires_grad = False


class LabeledImages(Dataset):
    def __init__(self, ids: list, labels: np.ndarray, transform: T.Compose):
        self.images = ImageDataset(ids, transform)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple:
        """Image i after the transform, and its head column."""
        return self.images[i], self.labels[i]


def head_columns(ids: list, classes: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """Head column of each id's subclass; every id must belong to one of the head's classes."""
    by_id = table.set_index("id")
    subclass = by_id.loc[ids, "subclass"].to_numpy()
    columns = np.searchsorted(classes, subclass)
    assert np.array_equal(classes[columns], subclass)
    return columns


def param_groups(tuned: Tuned) -> list:
    """AdamW parameter groups: the unfrozen backbone at FT_BACKBONE_LR, the head at FT_HEAD_LR."""
    backbone_params = []
    for p in tuned.backbone.parameters():
        if p.requires_grad:
            backbone_params.append(p)
    head_params = list(tuned.head.parameters())
    groups = []
    groups.append({"params": backbone_params, "lr": FT_BACKBONE_LR})
    groups.append({"params": head_params, "lr": FT_HEAD_LR})
    return groups


def finetune(tuned: Tuned, train_set: LabeledImages, val_ids: list, y_val: np.ndarray, clean: T.Compose,
             epochs: int, seed: int, device: str, workers: int) -> None:
    """LP-FT: train the unfrozen top of the backbone and the head, printing train loss and val accuracy each epoch."""
    torch.manual_seed(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(train_set, batch_size=FT_BATCH, shuffle=True, generator=generator, num_workers=workers)
    freeze_lower_half(tuned.backbone)
    groups = param_groups(tuned)
    optimizer = torch.optim.AdamW(groups, weight_decay=FT_WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    # fp16 gradients can round to zero; the scaler multiplies the loss up before backward and divides it out before the step.
    scaler = torch.amp.GradScaler(device)
    counts = torch.bincount(train_set.labels, minlength=tuned.head.out_features)
    # Logit adjustment, as in Phase 3: log class share is added inside the loss only.
    log_prior = torch.log(counts / counts.sum())
    log_prior = log_prior.to(device)
    for epoch in range(epochs):
        tuned.train()
        total = 0.0
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16):
                logits = tuned(x)
                loss = F.cross_entropy(logits + log_prior, y)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item() * len(y)
        tuned.eval()
        val_logits = extract(tuned, val_ids, clean, device)
        val_pred = val_logits.argmax(dim=1)
        val_acc = np.mean(val_pred.numpy() == y_val)
        print(f"epoch {epoch + 1}/{epochs}: train loss {total / len(train_set):.4f} | val accuracy {val_acc:.4f}")


def state_copy(module: nn.Module) -> dict:
    """A CPU copy of every tensor in the module's state."""
    saved = {}
    for name, t in module.state_dict().items():
        saved[name] = t.detach().to("cpu", copy=True)
    return saved


def blend(start: dict, trained: dict, alpha: float) -> dict:
    """WiSE-FT weights, tensor by tensor: (1 - alpha) * start + alpha * trained."""
    blended = {}
    for name in start:
        blended[name] = (1 - alpha) * start[name] + alpha * trained[name]
    return blended


def blend_arrays(tuned: Tuned, blended: dict, round_name: str, lp_arrays: dict, labeled_ids: list,
                 clean: T.Compose, device: str) -> dict:
    """Load blended weights, then tuned z for every labeled (and, in the final round, test) image and plain logits in the Phase 3 layout."""
    tuned.load_state_dict(blended)
    tuned.eval()
    z = extract(tuned.backbone, labeled_ids, clean, device)
    head = copy.deepcopy(tuned.head)
    head = head.to("cpu")
    mean = tuned.mean.cpu()
    std = tuned.std.cpu()
    out = {"classes": lp_arrays["classes"], "mean": mean.numpy(), "std": std.numpy(), "ids": np.array(labeled_ids), "z": z.numpy()}
    out["W"] = head.weight.detach().numpy()
    out["b"] = head.bias.detach().numpy()
    # z rows follow labeled_ids, the same order as the features files, so rows_of finds each scored image.
    lookup = {"ids": labeled_ids}
    if round_name != "final":
        eval_ids = lp_arrays["eval_ids"].tolist()
        out["eval_ids"] = lp_arrays["eval_ids"]
        eval_rows = rows_of(lookup, eval_ids)
        out["eval_logits"] = plain_logits(head, z[eval_rows], mean, std)
        return out
    val_ids = lp_arrays["val_ids"].tolist()
    test_ids = lp_arrays["test_ids"].tolist()
    z_test = extract(tuned.backbone, test_ids, clean, device)
    out["val_ids"] = lp_arrays["val_ids"]
    val_rows = rows_of(lookup, val_ids)
    out["val_logits"] = plain_logits(head, z[val_rows], mean, std)
    out["test_ids"] = lp_arrays["test_ids"]
    out["z_test"] = z_test.numpy()
    out["test_logits"] = plain_logits(head, z_test, mean, std)
    return out


def blend_path(alpha: float, round_name: str, seed: int) -> Path:
    """Where one blend of one run is saved: outputs/lpft/dinov2/aALPHA/ROUND/seedS.npz, ALPHA in percent."""
    percent = round(alpha * 100)
    return OUTPUTS / "lpft" / "dinov2" / f"a{percent}" / round_name / f"seed{seed}.npz"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", required=True, choices=ROUNDS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=0, help="image-loading processes: 0 is enough on a Mac, 4 to 8 on a GPU server")
    args = parser.parse_args()
    table = labeled_table()
    splits = json.loads(SPLITS.read_text())
    device = pick_device()
    tuned, lp_arrays, img_mean, img_std = build_tuned(args.round, args.seed)
    tuned = tuned.to(device)
    classes = lp_arrays["classes"]
    if args.round != "final":
        check_hidden(splits["rounds"][args.round], classes)
    train_ids, eval_ids, known_ids = round_ids(splits, args.round)
    y = head_columns(train_ids, classes, table)
    y_known = head_columns(known_ids, classes, table)
    clean = clean_transform(img_mean, img_std)
    train_set = LabeledImages(train_ids, y, aug_transform(img_mean, img_std))
    print(f"round {args.round}, seed {args.seed}, device {device}: {len(train_ids)} training photos, {len(classes)} classes")

    start_time = time.time()
    start = state_copy(tuned)
    finetune(tuned, train_set, known_ids, y_known, clean, FT_EPOCHS, args.seed, device, args.workers)
    trained = state_copy(tuned)
    labeled_ids = table["id"].tolist()
    for alpha in FT_ALPHAS:
        blended = blend(start, trained, alpha)
        out = blend_arrays(tuned, blended, args.round, lp_arrays, labeled_ids, clean, device)
        path = blend_path(alpha, args.round, args.seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **out)
        print(f"alpha {alpha}: saved {path.relative_to(ROOT)}")
    print(f"total {(time.time() - start_time) / 60:.1f} min")


if __name__ == "__main__":
    main()
