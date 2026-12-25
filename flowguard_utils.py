import numpy as np

def replace_inf_with_nan(X):
    X = np.asarray(X, dtype=np.float64)
    return np.where(np.isinf(X), np.nan, X)

def signed_log(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))

def to_float32(X):
    return np.asarray(X, dtype=np.float32)