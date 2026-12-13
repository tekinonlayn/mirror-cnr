"""Statistics used in the paper: AUROC (Mann-Whitney, ties averaged), operating-point metrics, cluster bootstrap."""
import numpy as np


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    s = score[order]
    rank = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        rank[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((rank[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def operating_point(pred, label):
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    tp, fp = int((pred & label).sum()), int((pred & ~label).sum())
    fn, tn = int((~pred & label).sum()), int((~pred & ~label).sum())
    sens = tp / (tp + fn) if tp + fn else float('nan')
    spec = tn / (tn + fp) if tn + fp else float('nan')
    prec = tp / (tp + fp) if tp + fp else float('nan')
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, sensitivity=sens, specificity=spec, precision=prec,
                balanced_accuracy=(sens + spec) / 2)


def cluster_bootstrap(stat, groups, n_boot=2000, seed=2026):
    """95% percentile interval of stat(indices) when whole clusters (e.g. patients) are resampled."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        v = stat(np.concatenate([idx[g] for g in pick]))
        if np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
