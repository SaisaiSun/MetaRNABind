"""
AdaMBind-RNA: 评价指标
========================
回归任务：MSE, R², Pearson, Spearman, CI
"""
import numpy as np
from math import sqrt
from scipy import stats
from sklearn.metrics import r2_score


def rmse(y, f):
    return sqrt(((y - f) ** 2).mean(axis=0))


def mse(y, f):
    return float(((y - f) ** 2).mean(axis=0))


def rsquare(y, f):
    return r2_score(y, f)


def pearson(y, f):
    rp = np.corrcoef(y, f)[0, 1]
    return float(rp)


def spearman(y, f):
    rs = stats.spearmanr(y, f)[0]
    return float(rs)


def ci(y, f):
    """
    Concordance Index (CI).
    衡量预测值与真实值排序一致性的比例。
    """
    ind = np.argsort(y)
    y = y[ind]
    f = f[ind]
    i = len(y) - 1
    j = i - 1
    z = 0.0
    S = 0.0
    while i > 0:
        while j >= 0:
            if y[i] > y[j]:
                z = z + 1
                u = f[i] - f[j]
                if u > 0:
                    S = S + 1
                elif u == 0:
                    S = S + 0.5
            j = j - 1
        i = i - 1
        j = i - 1
    return float(S / z) if z > 0 else 0.0
