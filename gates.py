import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax, logit, logsumexp
from sklearn.linear_model import LogisticRegression

from config import N_SUP, T_BOUNDS, GATE_C, EPS, STRETCH_EPS


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """T that minimizes the mean negative log-likelihood of softmax(logits / T) on labels y."""
    rows = np.arange(len(y))

    def nll(T: float) -> float:
        log_p = log_softmax(logits / T, axis=1)
        # Row i's log-probability of its true label y[i].
        return -log_p[rows, y].mean()

    result = minimize_scalar(nll, bounds=T_BOUNDS, method="bounded")
    return float(result.x)


def superclass_probs(p_sub: np.ndarray, col_super: np.ndarray) -> np.ndarray:
    """P_sup (n, N_SUP): sum of p_sub over the head columns of each superclass."""
    K = len(col_super)
    onehot = np.zeros((K, N_SUP))
    onehot[np.arange(K), col_super] = 1.0
    # Column c of p_sub @ onehot adds up the columns k with col_super[k] == c.
    return p_sub @ onehot


def msp(p: np.ndarray) -> np.ndarray:
    """Largest probability in each row."""
    return p.max(axis=1)


def top2(p: np.ndarray) -> np.ndarray:
    """Sum of the two largest probabilities in each row: near 1 when the head is torn between just two classes."""
    # After partitioning, the last two columns hold each row's two largest values.
    parted = np.partition(p, -2, axis=1)
    return parted[:, -2:].sum(axis=1)


def energy(logits: np.ndarray) -> np.ndarray:
    """logsumexp of each row of plain logits: a smooth maximum that keeps their overall size."""
    return logsumexp(logits, axis=1)


def unit_rows(x: np.ndarray) -> np.ndarray:
    """Each row scaled to length 1, so a dot product of two rows is their cosine similarity."""
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def knn(z: np.ndarray, album: np.ndarray, k: int) -> np.ndarray:
    """k-th largest cosine similarity of each row of z to the album."""
    z_unit = unit_rows(z)
    album_unit = unit_rows(album)
    sim = z_unit @ album_unit.T
    # After partitioning, column -k holds the k-th largest value of each row.
    top = np.partition(sim, -k, axis=1)
    return top[:, -k]


def class_knn(z: np.ndarray, album: np.ndarray, album_cols: np.ndarray, guess: np.ndarray, k: int) -> np.ndarray:
    """k-th largest cosine similarity of each row of z to the album images of the head column it guessed."""
    z_unit = unit_rows(z)
    album_unit = unit_rows(album)
    sim = z_unit @ album_unit.T
    # Album images of any other class drop below every real similarity, so only the guessed class counts.
    other_class = album_cols[None, :] != guess[:, None]
    sim[other_class] = -np.inf
    top = np.partition(sim, -k, axis=1)
    return top[:, -k]


def class_spread(album: np.ndarray, album_cols: np.ndarray, K: int, k: int) -> np.ndarray:
    """For each of the K head columns, the median k-th nearest similarity among its own album images."""
    album_unit = unit_rows(album)
    spread = np.zeros(K)
    for c in range(K):
        members = album_unit[album_cols == c]
        assert len(members) > k
        sim = members @ members.T
        # Each image's similarity to itself (1.0) is the largest, so the (k+1)-th largest is its k-th nearest other image.
        top = np.partition(sim, -(k + 1), axis=1)
        spread[c] = np.median(top[:, -(k + 1)])
    return spread


def within(p_sub: np.ndarray, P_sup: np.ndarray, col_super: np.ndarray) -> np.ndarray:
    """Top subclass probability inside the predicted superclass, divided by that superclass's probability."""
    c_hat = P_sup.argmax(axis=1)
    rows = np.arange(len(c_hat))
    # in_c_hat[i, k] is True when head column k belongs to row i's predicted superclass.
    in_c_hat = col_super[None, :] == c_hat[:, None]
    p_in = np.where(in_c_hat, p_sub, 0.0)
    top = p_in.max(axis=1)
    return top / P_sup[rows, c_hat]


def stretch(s: np.ndarray) -> np.ndarray:
    """logit of a score bounded in [0, 1], so a gate can tell 0.99 from 0.999; clipped to stay finite."""
    clipped = np.clip(s, STRETCH_EPS, 1 - STRETCH_EPS)
    return logit(clipped)


def fit_gate(S: np.ndarray, is_novel: np.ndarray, weight: np.ndarray) -> tuple:
    """Fit q = sigmoid(S @ a + b), the chance an image is novel; S has one row per image and one column per score."""
    model = LogisticRegression(C=GATE_C)
    model.fit(S, is_novel, sample_weight=weight)
    a = model.coef_[0]
    b = float(model.intercept_[0])
    if (a >= 0).any():
        print(f"note: gate slopes a = {a.round(3)}; a slope >= 0 means that score rates novel images as more familiar")
    return a, b


def prior_shift(pi_val: float, pi_test: float) -> float:
    """Logit-scale shift that moves a gate fitted at novel share pi_val to novel share pi_test."""
    return float(logit(pi_test) - logit(pi_val))


def gate_prob(S: np.ndarray, a: np.ndarray, b: float, shift: float) -> np.ndarray:
    """q = sigmoid(S @ a + b + shift): the chance each image is novel."""
    return expit(S @ a + b + shift)


def clip_rows(probs: np.ndarray) -> np.ndarray:
    """Raise every probability to at least EPS, then rescale each row to sum to 1."""
    clipped = np.clip(probs, EPS, None)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    assert np.allclose(clipped.sum(axis=1), 1.0)
    return clipped


def combine(p_sub: np.ndarray, P_sup: np.ndarray, q_sup: np.ndarray, q_sub: np.ndarray) -> tuple:
    """Final superclass (n, N_SUP + 1) and subclass (n, K + 1) probabilities, novel in the last column."""
    known = 1 - q_sup
    sup_known = known[:, None] * P_sup
    sup_probs = np.column_stack([sup_known, q_sup])
    # A subclass is novel if its superclass is novel, or if the superclass is known but the subclass is new.
    sub_novel = q_sup + known * q_sub
    known_sub = known * (1 - q_sub)
    sub_known = known_sub[:, None] * p_sub
    sub_probs = np.column_stack([sub_known, sub_novel])
    sup_probs = clip_rows(sup_probs)
    sub_probs = clip_rows(sub_probs)
    return sup_probs, sub_probs
