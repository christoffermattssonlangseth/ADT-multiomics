"""Grouped validation and batched elastic-net logistic fits for PXD061070."""
from dataclasses import dataclass

import numpy as np
from scipy import special, stats

ELASTIC_GRID = tuple((l1, ridge) for l1 in (.10, .30) for ridge in (.20, .60))
SPARSE_GRID = (5, 10, 20, 50)
MODELS = ("oxphos", "oxphos_rule", "elastic_net", "paired_elastic_net", "sparse", "elastic_net_run")
METRICS = ("AUC", "balanced_accuracy", "pair_accuracy")


def standardize(train, test):
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1)
    return (train - center) / scale, (test - center) / scale, scale


@dataclass
class Fold:
    train: np.ndarray
    test: np.ndarray
    x: np.ndarray
    z: np.ndarray
    scale: np.ndarray
    observed: np.ndarray
    ox: np.ndarray
    ox_test: np.ndarray
    ox_scale: float
    ox_members: np.ndarray
    run: np.ndarray
    run_test: np.ndarray


def prepare(x, run, genes, ox_genes, train, test):
    n_features = x.shape[2]
    raw_train = x[train].reshape(-1, n_features)
    raw_test = x[test].reshape(-1, n_features)
    observed = np.isfinite(x[train])
    # Median replacement is estimated from training samples only.
    seen = observed.any(axis=(0, 1))
    median = np.zeros(n_features)
    median[seen] = np.nanmedian(raw_train[:, seen], axis=0)
    imputed_train = np.where(np.isfinite(raw_train), raw_train, median)
    imputed_test = np.where(np.isfinite(raw_test), raw_test, median)
    train_x, test_x, scale = standardize(imputed_train, imputed_test)
    # Construct the Hallmark score from proteins complete in training, using
    # one group per gene. For ties use mean abundance, then original group ID.
    abundance = imputed_train.mean(axis=0)
    eligible = np.flatnonzero(observed.all(axis=(0, 1)) & np.isin(genes, tuple(ox_genes)))
    order = eligible[np.argsort(-abundance[eligible], kind="stable")]
    _, idx = np.unique(genes[order], return_index=True)
    members = order[idx]
    assert len(members) > 0
    ox, ox_test, ox_scale = standardize(imputed_train[:, members].mean(axis=1, keepdims=True),
                                       imputed_test[:, members].mean(axis=1, keepdims=True))
    run_x, run_test, _ = standardize(run[train].reshape(-1, 1), run[test].reshape(-1, 1))
    return Fold(train, test, train_x, test_x, scale, observed, ox, ox_test,
                float(ox_scale[0]), members, run_x, run_test)


def label_matrix(signs):
    return ((signs[:, None, :] * np.array([-1, 1])[None, :, None] + 1) / 2
            ).reshape(2 * len(signs), -1)


def coverage(observed, y):
    """Apply the published coverage rule inside each training split and relabeling."""
    n = len(observed)
    complete = observed.all(axis=1).sum(axis=0)
    detected = observed.reshape(2 * n, -1).astype(np.float32)
    post = detected.T @ y.astype(np.float32)
    pre = detected.sum(axis=0)[:, None] - post
    return ((complete[:, None] >= np.ceil(.50 * n)) &
            (np.minimum(post, pre) >= np.ceil(.60 * n)))


def pair_center(x):
    pairs = x.reshape(-1, 2, x.shape[-1])
    return (pairs - pairs.mean(axis=1, keepdims=True)).reshape(x.shape)


def elastic(x, y, keep, grid, *, dtype=np.float64, ridge_only=1):
    """Fit multiple binary targets with accelerated proximal gradient.

    Penalize the mean logistic loss using L1 on features and L2 on features
    and intercept. Ridge strength is relative to the design's smoothness
    bound. L1 strength is relative to the largest eligible score at zero.
    """
    x = np.ascontiguousarray(x, dtype=dtype)
    y = np.ascontiguousarray(y, dtype=dtype)
    n = len(x)
    lipschitz = float(np.linalg.eigvalsh(x @ x.T)[-1]) / (4 * n)
    if lipschitz < 1e-12:
        return np.zeros((len(grid), x.shape[1], y.shape[1]), dtype=dtype)
    zero_grad = abs(x.T @ (y - .5) / n)
    zero_grad[-ridge_only:] = 0
    max_score = np.max(np.where(keep, zero_grad, 0), axis=0)
    outputs = []
    for l1_fraction, ridge_fraction in grid:
        ridge = ridge_fraction * lipschitz
        step = 1 / (lipschitz + ridge)
        threshold = np.broadcast_to(l1_fraction * max_score * step, (x.shape[1], y.shape[1])).copy()
        threshold[-ridge_only:] = 0
        momentum = (np.sqrt(lipschitz + ridge) - np.sqrt(ridge)) / (
            np.sqrt(lipschitz + ridge) + np.sqrt(ridge))
        coef = np.zeros_like(threshold)
        extrapolate = coef
        for iteration in range(1, 81):
            gradient = x.T @ (special.expit(x @ extrapolate) - y) / n
            proposal = extrapolate * (1 - step * ridge) - step * gradient
            updated = np.sign(proposal) * np.maximum(abs(proposal) - threshold, 0)
            updated *= keep
            # A change in coefficients below this threshold also yields a
            # negligible change in linear scores at these matrix dimensions.
            if iteration % 8 == 0 and np.max(abs(updated - coef)) < 5e-8:
                coef = updated
                break
            extrapolate = updated + momentum * (updated - coef)
            coef = updated
        outputs.append(coef)
    return np.stack(outputs)


def with_intercept(x):
    return np.column_stack([x, np.ones(len(x))])


def candidates(split, signs, model, observed=False):
    """Return candidate logits, coefficients, and eligible features for a split."""
    y = label_matrix(signs[split.train])
    if model == "oxphos":
        x, z = with_intercept(split.ox), with_intercept(split.ox_test)
        keep = np.ones((x.shape[1], y.shape[1]), dtype=bool)
        grid = ((0., .20),)
    else:
        keep = coverage(split.observed, y)
        x, z = split.x, split.z
        if model == "sparse":
            assert y.shape[1] == 1
            d = (x[1::2] - x[::2]) * signs[split.train]
            rank = abs(d.mean(axis=0)) / np.maximum(d.std(axis=0, ddof=1), 1e-8)
            eligible = np.flatnonzero(keep[:, 0])
            indices = eligible[np.argsort(-rank[eligible], kind="stable")][:max(SPARSE_GRID)]
            collected, coefs = [], []
            for k in SPARSE_GRID:
                cols = indices[:k]
                weights = elastic(with_intercept(x[:, cols]), y,
                                  np.ones((len(cols) + 1, 1), dtype=bool), ((0., .20),))[0]
                collected.append(with_intercept(z[:, cols]) @ weights)
                full = np.zeros((x.shape[1] + 1, 1))
                full[cols], full[-1] = weights[:-1], weights[-1]
                coefs.append(full)
            return np.stack(collected), np.stack(coefs) if observed else None, keep[:, 0]
        if model == "paired_elastic_net":
            x, z = pair_center(x), pair_center(z)
        if model == "elastic_net_run":
            x, z = np.hstack([x, split.run]), np.hstack([z, split.run_test])
            keep = np.vstack([keep, np.ones(y.shape[1], dtype=bool)])
        x, z = with_intercept(x), with_intercept(z)
        keep = np.vstack([keep, np.ones(y.shape[1], dtype=bool)])
        grid = ELASTIC_GRID
    # Use the same single-precision fitter for observed and permuted elastic
    # net models. Tiny models use double precision.
    dtype = np.float32 if len(grid) > 1 else np.float64
    coef = elastic(x, y, keep, grid, dtype=dtype, ridge_only=2 if model == "elastic_net_run" else 1)
    logits = z.astype(dtype) @ coef
    return logits, coef if observed else None, keep[:-1, 0]


def inner_splits(train, split_order):
    """Three balanced, label-independent validation folds of complete pairs."""
    order = split_order[np.isin(split_order, train)]
    for valid in np.array_split(order, 3):
        yield np.setdiff1d(train, valid), np.sort(valid)


def nested(x, run, genes, ox_genes, signs, models):
    """Leave out each entire pair. Every inner transform excludes validation pairs."""
    n, n_draws = signs.shape
    predicted = {key: np.zeros((n, 2, n_draws)) for key in models}
    observed = signs.shape[1] == 1
    fits = []
    indices = np.arange(n)
    split_order = np.random.default_rng(12807).permutation(n)
    for holdout in indices:
        test = np.array([holdout])
        train = indices[indices != holdout]
        split = prepare(x, run, genes, ox_genes, train, test)
        fitted = [m for m in models if m not in ("oxphos", "oxphos_rule")]
        losses = {m: np.zeros((len(SPARSE_GRID if m == "sparse" else ELASTIC_GRID), n_draws))
                  for m in fitted}
        if fitted:
            for inner_train, inner_valid in inner_splits(train, split_order):
                inner = prepare(x, run, genes, ox_genes, inner_train, inner_valid)
                y = label_matrix(signs[inner_valid])
                for model in fitted:
                    logits, _, _ = candidates(inner, signs, model)
                    losses[model] += (np.logaddexp(0, logits) - y * logits).sum(axis=1)
        for model in models:
            if model == "oxphos_rule":
                predicted[model][holdout] = -pair_center(split.ox_test) * split.ox_scale
                continue
            best = (np.argmin(losses[model], axis=0) if model in losses else np.zeros(n_draws, dtype=int))
            logits, coef, eligible = candidates(split, signs, model, observed=observed)
            predicted[model][holdout] = logits[best, :, np.arange(n_draws)].T
            if observed:
                fits.append(dict(holdout=holdout, model=model, choice=int(best[0]),
                                 coef=coef[best[0], :, 0], eligible=eligible,
                                 ox_members=split.ox_members.tolist(), ox_scale=split.ox_scale,
                                 valid_log_loss=(losses[model][:, 0] / (2 * len(train))
                                                 if model in losses else None)))
    return predicted, fits


def metric_array(scores, signs):
    """All metrics compared to the labels of each assignment."""
    n = len(scores)
    post = np.where(signs > 0, scores[:, 1], scores[:, 0])
    pre = np.where(signs > 0, scores[:, 0], scores[:, 1])
    ranks = stats.rankdata(np.concatenate([pre, post], axis=0), axis=0)
    auc = (ranks[n:].sum(axis=0) - n * (n + 1) / 2) / n**2
    balanced = ((post >= 0).mean(axis=0) + (pre < 0).mean(axis=0)) / 2
    pair = ((post > pre).mean(axis=0) + .5 * (post == pre).mean(axis=0))
    return np.stack([auc, balanced, pair], axis=1)


def subject_bootstrap(scores, weights):
    pre, post = scores.T
    gap = post[:, None] - pre
    win = (gap > 0) + .5 * (gap == 0)
    n = len(scores)
    auc = ((weights @ win) * weights).sum(axis=1) / n**2
    ba = weights @ ((post >= 0) * .5 + (pre < 0) * .5) / n
    pair = weights @ np.diag(win) / n
    return np.column_stack([auc, ba, pair])
