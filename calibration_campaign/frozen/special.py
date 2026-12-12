"""NumPy and stdlib special functions when SciPy is absent from the stand."""

import math
import numpy as np

try:
    from scipy.special import expit, logit, ndtr, softmax
except ImportError:
    _erfc = np.vectorize(math.erfc, otypes=[float])

    def ndtr(x):
        return .5*_erfc(-np.asarray(x)/math.sqrt(2.))

    def expit(x):
        return np.exp(-np.logaddexp(0., -np.asarray(x)))

    def logit(x):
        return np.log(x) - np.log1p(-x)

    def softmax(x, axis=None):
        e = np.exp(x-np.max(x, axis=axis, keepdims=True))
        return e / np.sum(e, axis=axis, keepdims=True)
