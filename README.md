# Unknown Breed, Known Animal

**Transfer learning for hierarchical open-set image classification**

Final project for **COMS 4776: Neural Networks and Deep Learning**, Columbia University, Fall 2026.

## The task

Every 64×64 image gets two labels:

- **Superclass:** bird, dog, reptile, or *novel* (an animal group never seen in training).
- **Subclass:** one of 87 known subclasses, or *novel*.

Training has 6,288 labeled images of the known classes only (49 to 102 per subclass). The 11,180 test images add one unseen superclass and many unseen subclasses, and the class mix differs from training.

## Approach

```
image ─► frozen pretrained backbone ─► features ─► linear head ─────────────► "which known class?"
                                          └──────► familiarity scores ─► 2 novelty gates ─► "is it new?"
                                                                  probability tree ─► superclass + subclass labels
```

- **Frozen features:** five pretrained backbones (DINOv2 ViT-S/14 and ViT-B/14, ResNet-50 supervised and DINO, CLIP ViT-B/32), cached once. Five augmented views of every labeled image are cached too.
- **Linear head:** trained on the augmented views with logit adjustment, then calibrated with a temperature fitted on validation images.
- **Novelty gates:** one logistic regression per level turns familiarity scores into the probability that an image is new. The scores are nearest-neighbor similarity, softmax confidence, and two subclass scores we added: `top2` (the head is torn between two known look-alikes) and `cknn_rel` (closeness to the predicted class, relative to that class's usual spread).
- **Mock rounds:** practice splits that hide known classes so they act as new ones. The gates are fitted on them and then shifted to the test's share of new images.
- **Final entry:** the subclass column comes from DINOv2 ViT-B. The superclass column comes from the DINOv2 ViT-S nearest-neighbor gate, with both heads' superclass probabilities averaged.

## Results

Class leaderboard, accuracy in %:

| | Superclass: all / seen / unseen | Subclass: all / seen / unseen |
|---|---|---|
| CLIP ViT-B/32 baseline | 80.42 / 99.14 / 32.91 | 13.10 / 60.75 / 0.24 |
| First entry (v1) | 95.99 / 95.27 / 97.82 | 89.19 / 60.50 / 96.94 |
| v3: new subclass gate | 95.99 / 95.27 / 97.82 | 91.48 / 73.79 / 96.26 |
| v4: subclass column from ViT-B | 95.99 / 95.27 / 97.82 | 92.74 / 78.88 / 96.48 |
| **Final entry (v5)** | **96.51 / 95.96 / 97.91** | **92.74 / 78.88 / 96.48** |

What we learned:

- **New animals are easy to spot:** feature distance detects them almost perfectly on every backbone (AUROC 0.993 to 1.000). **New subclasses are hard:** they need scores that account for what is normal for each known class.
- **Better separation, not a looser gate,** raised seen-subclass accuracy from 60.50% to 78.88%, while unseen accuracy moved by at most 0.7 points.
- **Most remaining superclass errors come from atypical subclasses:** penguins, for example, are mistaken for a new animal. We suspect that fixing this takes semantic knowledge (a penguin is a bird), but we did not test it.
- **Fine-tuning has a trade-off:** LP-FT of half of DINOv2 ViT-S improved every subclass novelty score, but at a small cost in superclass accuracy (table below). Our validation forecast still favored the larger frozen ViT-B, so we did not submit LP-FT.

Mock-round accuracy in %, seeds 0 and 1:

| DINOv2 ViT-S | Superclass | Subclass: all / seen / unseen |
|---|---|---|
| Frozen | 99.67 | 91.32 / 78.17 / 94.82 |
| LP-FT, alpha = 1 | 98.42 | 91.78 / 80.77 / 94.71 |

## Repository

| File | Purpose |
|---|---|
| `config.py` | paths and constants |
| `data.py` | image tables, transforms, dataset |
| `make_splits.py` | validation split and mock rounds (`data/splits.json`) |
| `backbones.py` | loads the five pretrained backbones |
| `cache_features.py` | caches clean and augmented features for one backbone |
| `train_head.py` | trains the linear heads (final round and mock rounds) |
| `gates.py` | shared math: temperature, familiarity scores, gates, probability tree |
| `evaluate.py` | mock-round evaluation (writes `results/metrics.csv`, `results/auroc.csv`) |
| `predict.py` | test predictions in the leaderboard format |
| `finetune.py` | LP-FT of DINOv2 ViT-S with WiSE-FT weight blending (GPU recommended) |
| `experiments/forecast_lpft.py` | validation forecast of the subclass leaderboard for frozen ViT-S, frozen ViT-B and LP-FT |
| `experiments/leave_three_out_build.py` | 29 leave-three-out rounds: superclass clues saved to `outputs/leave_three_out/clues.npz` |
| `experiments/leave_three_out_analyze.py` | superclass gates, extra clues and the two-head average on those rounds; v5 forecast |
| `experiments/tta.py` | test-time augmentation on the mock rounds (DINOv2 ViT-S) |
| `results/` | the measured metrics from our experiments (CSV) |

## Setup

Python 3.11, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

The course data is not included. Place it as follows:

```
data/raw/train_images/
data/raw/test_images/
data/raw/train_data.csv
data/raw/superclass_mapping.csv
data/raw/subclass_mapping.csv
```

Create the folder for the cached features, which is not tracked by git:

```bash
mkdir -p features
```

## Reproduce

Splits, features, heads and mock-round evaluation:

```bash
.venv/bin/python make_splits.py
for b in dinov2 dinov2_b resnet50_sup resnet50_dino clip; do .venv/bin/python cache_features.py --backbone $b; done
for b in dinov2 dinov2_b resnet50_sup resnet50_dino clip; do for r in final 1 2 3; do for s in 0 1 2; do
  .venv/bin/python train_head.py --backbone $b --round $r --seed $s; done; done; done
for b in dinov2 dinov2_b resnet50_sup resnet50_dino clip; do .venv/bin/python evaluate.py --backbone $b; done
```

Leaderboard entries (each writes one file to `submissions/`):

```bash
# v1
.venv/bin/python predict.py --backbone dinov2 --sup_score knn --sub_score msp_sub
# v3
.venv/bin/python predict.py --backbone dinov2 --sup_score knn --sub_score top2+cknn_rel
# v4
.venv/bin/python predict.py --backbone dinov2_b --sup_backbone dinov2 --sup_score knn --sub_score top2+cknn_rel
# v5 (final): submissions/dinov2_b_lp_sup-dinov2-avg_knn_top2+cknn_rel.csv
.venv/bin/python predict.py --backbone dinov2_b --sup_backbone dinov2 --sup_average --sup_score knn --sub_score top2+cknn_rel
```

Optional fine-tuning study (needs a GPU, and the DINOv2 ViT-S features and heads from above):

```bash
for s in 0 1; do for r in final 1 2 3; do .venv/bin/python finetune.py --round $r --seed $s --workers 4; done; done
for a in 0.25 0.5 0.75 1.0; do .venv/bin/python evaluate.py --backbone dinov2 --mode lpft --alpha $a; done
# Variant that keeps the frozen features for the distance scores
for a in 0.25 0.5 0.75 1.0; do .venv/bin/python evaluate.py --backbone dinov2 --mode lpft --alpha $a --frozen_distance; done
```

Experiments behind the report's analyses (each needs the features and heads from above; `forecast_lpft.py` also needs the fine-tuning outputs):

```bash
# Validation forecast: frozen ViT-S, frozen ViT-B and every LP-FT setting
.venv/bin/python experiments/forecast_lpft.py
# Leave-three-out rounds, extra superclass clues, two-head average and the v5 forecast
.venv/bin/python experiments/leave_three_out_build.py
.venv/bin/python experiments/leave_three_out_analyze.py
# Test-time augmentation
.venv/bin/python experiments/tta.py
```

Feature caching takes about 23 minutes on an Apple M4 Pro; the heads and the evaluation take minutes. The fine-tuning study took 43 minutes on a free Colab T4 GPU. Seeds are fixed, so reruns on the same machine reproduce the submission files exactly.

## Not included

The report also describes these ideas that did not help. They were temporary edits to the main files that were not kept, so this repository has no code for them:

- extra mock rounds
- per-superclass gates

## Authors

Aashir Khan, Joon Young Park and Shopnil Shahriar. The report lists each member's contributions.
