"""Accuracy, calibration and selective-prediction metrics, temperature scaling and bootstrap tests."""
import numpy as np
import torch


def fit_temperature(logp, y, grid=None):
    """logp [n, V] log-probabilities (or logits), y [n]; returns T minimising NLL on these data."""
    lp = torch.as_tensor(logp, dtype=torch.float64)
    yy = torch.as_tensor(y)
    grid = grid if grid is not None else np.exp(np.linspace(np.log(0.05), np.log(20), 300))
    best, bt = 1e18, 1.0
    for T in grid:
        nll = -torch.log_softmax(lp / T, -1)[torch.arange(len(yy)), yy].mean().item()
        if nll < best:
            best, bt = nll, float(T)
    return bt


def probs(logp, T=1.0):
    return torch.softmax(torch.as_tensor(logp, dtype=torch.float64) / T, -1).numpy()


def ece(p, y, n_bins=15):
    conf = p.max(1)
    pred = p.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def brier(p, y):
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1
    return float(((p - oh) ** 2).sum(1).mean())


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def aurc(p, y):
    """area under the risk-coverage curve when abstaining on the least confident answers (lower is better)."""
    conf = p.max(1)
    err = (p.argmax(1) != y).astype(float)
    order = np.argsort(-conf, kind="stable")
    risks = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    return float(risks.mean())


def risk_at_coverage(p, y, cov=0.8):
    conf = p.max(1)
    err = (p.argmax(1) != y).astype(float)
    order = np.argsort(-conf, kind="stable")
    k = max(1, int(round(cov * len(y))))
    return float(err[order[:k]].mean())


def all_metrics(p, y):
    return {"acc": float((p.argmax(1) == y).mean()), "ece": ece(p, y), "brier": brier(p, y), "nll": nll(p, y),
            "aurc": aurc(p, y), "risk@80": risk_at_coverage(p, y, 0.8)}


def cluster_bootstrap(correct_a, correct_b, clusters, n=2000, seed=0):
    """paired cluster bootstrap over scenes/frames for the accuracy difference a - b.
    returns (diff, ci_low, ci_high, two-sided p)"""
    rng = np.random.default_rng(seed)
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    da = np.bincount(inv, weights=np.asarray(correct_a, float))
    db = np.bincount(inv, weights=np.asarray(correct_b, float))
    cnt = np.bincount(inv)
    diff = (da.sum() - db.sum()) / cnt.sum()
    boots = []
    for _ in range(n):
        s = rng.integers(0, len(uniq), len(uniq))
        boots.append((da[s].sum() - db[s].sum()) / cnt[s].sum())
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(diff), float(lo), float(hi), float(min(1.0, max(p, 1.0 / n)))  # zero differences count in both tails


def bootstrap_ci(values, clusters, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    s_ = np.bincount(inv, weights=np.asarray(values, float))
    c_ = np.bincount(inv)
    m = s_.sum() / c_.sum()
    bs = []
    for _ in range(n):
        s = rng.integers(0, len(uniq), len(uniq))
        bs.append(s_[s].sum() / c_[s].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(m), float(lo), float(hi)


def mcnemar(correct_a, correct_b):
    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    from scipy.stats import binomtest
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(n01, n01 + n10, 0.5).pvalue)
