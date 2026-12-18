"""Stage 6, benchmarking: selection metrics shared by training and the benchmark script."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ACCEPTANCES = ((0.10, "10%"), (0.01, "1%"), (0.001, "0.1%"))


def threshold_at(bg, acc):
    """Score threshold that accepts a fraction `acc` of the background."""
    return float(np.quantile(bg, 1.0 - acc))


def eff_at(bg, sig, acc):
    """Signal efficiency at background acceptance `acc`, and its binomial standard deviation."""
    e = float((sig > threshold_at(bg, acc)).mean())
    return e, float(np.sqrt(e * (1 - e) / len(sig)))


def roc_auc(bg, sig):
    return float(roc_auc_score(np.r_[np.zeros(len(bg)), np.ones(len(sig))], np.r_[bg, sig]))


def overlap(t_bg, s_bg, t, s, acc):
    """Fraction of the images selected by score t that score s also selects, each at background acceptance acc."""
    sel_t, sel_s = t > threshold_at(t_bg, acc), s > threshold_at(s_bg, acc)
    return float((sel_t & sel_s).sum() / max(int(sel_t.sum()), 1))


def correlation(t, s):
    return float(pearsonr(t, s)[0]), float(spearmanr(t, s)[0])
