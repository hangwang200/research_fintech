import numpy as np, pandas as pd
class _R:
    def __init__(s, statistic, pvalue): s.statistic, s.pvalue = statistic, pvalue
def spearmanr(a, b):
    a = pd.Series(np.asarray(a)).rank().values; b = pd.Series(np.asarray(b)).rank().values
    r = np.corrcoef(a, b)[0, 1]; n = len(a); t = r * np.sqrt((n - 2) / (1 - r * r))
    from math import erfc, sqrt
    return _R(r, erfc(abs(t) / sqrt(2)))
def roc_auc_score(y, x, sample_weight=None):
    y = np.asarray(y); x = np.asarray(x, float); w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    o = np.argsort(x, kind="mergesort"); y, x, w = y[o], x[o], w[o]
    # weighted Mann-Whitney with ties via average
    df = pd.DataFrame({"x": x, "p": w * (y == 1), "n": w * (y == 0)}).groupby("x").sum()
    cn = df.n.cumsum() - df.n
    return float(((df.p * (cn + 0.5 * df.n)).sum()) / (df.p.sum() * df.n.sum()))
def glm_logit(y, X, w=None):
    y = np.asarray(y, float); X = np.asarray(X, float); w = np.ones(len(y)) if w is None else np.asarray(w, float)
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); W = w * p * (1 - p)
        H = X.T @ (X * W[:, None]); g = X.T @ (w * (y - p))
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-8: break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se
