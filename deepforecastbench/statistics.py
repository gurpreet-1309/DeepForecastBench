import numpy as np
from scipy import stats

def diebold_mariano_test(actual, pred1, pred2):

    e1 = actual - pred1
    e2 = actual - pred2

    d = e1**2 - e2**2

    T = len(d)
    mean_d = np.mean(d)
    var_d = np.var(d, ddof=1)

    DM_stat = mean_d / np.sqrt(var_d / T)
    p_value = 2 * (1 - stats.t.cdf(abs(DM_stat), df=T-1))

    return DM_stat, p_value