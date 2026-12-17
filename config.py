from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits.json"
FEATURES = ROOT / "features"
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results"
SUBMISSIONS = ROOT / "submissions"
N_TEST = 11180

BACKBONES = ["dinov2", "dinov2_b", "resnet50_sup", "resnet50_dino", "clip"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
BATCH = 256
N_AUG = 5

HEAD_LR = 1e-3
HEAD_BATCH = 1024
HEAD_EPOCHS = 50
ROUNDS = ["final", "1", "2", "3"]
# Picked on round final, seed 0, from {1e-4, 1e-3, 1e-2}: all three tie on val accuracy, so the largest.
WEIGHT_DECAY = {"dinov2": 1e-2, "dinov2_b": 1e-2, "resnet50_sup": 1e-2, "resnet50_dino": 1e-2, "clip": 1e-2}

IMG_SIZE = 224
N_SUP = 3
N_SUB = 87
VAL_FRAC = 0.2
HIDE_FRAC = 0.1

MIX = {"seen": 0.21, "novel_sub": 0.51, "novel_super": 0.28}
PI_TEST_SUP = 0.28
PI_TEST_SUB = 0.70
KNN_KS = [1, 5, 10]
# Best mean superclass-gate AUROC over all backbones, seeds and rounds: k=5 0.9979, k=1 0.9978, k=10 0.9975.
KNN_K = 5
SUP_SCORES = ["msp_sup", "energy", "knn"]
# "a+b" is one gate fed two scores: q = sigmoid(a1 * s_a + a2 * s_b + b).
SUB_SCORES = ["msp_sub", "energy", "knn", "within", "msp_sub+knn", "top2+knn", "msp_sub+knn+top2",
              "top2+cknn_rel", "top2+knn+cknn_rel"]
LP_SEEDS = [0, 1, 2]
# LP-FT: the patch embedding and the first FROZEN_BLOCKS of dinov2's 12 transformer blocks stay frozen.
FROZEN_BLOCKS = 6
FT_BACKBONE_LR = 1e-5
FT_HEAD_LR = 1e-4
FT_WEIGHT_DECAY = 0.05
FT_EPOCHS = 10
FT_BATCH = 64
# WiSE-FT blends saved after training: weights = (1 - alpha) * start + alpha * tuned; alpha 0 is the lp model.
FT_ALPHAS = [0.25, 0.5, 0.75, 1.0]
FT_SEEDS = [0, 1]
T_BOUNDS = (0.05, 20.0)
GATE_C = 1e6
STRETCH_EPS = 1e-6
EPS = 1e-8
