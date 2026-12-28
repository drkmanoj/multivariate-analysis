# Unit III: One-sample Hotelling T-squared test
import numpy as np
from scipy.stats import f
rng = np.random.default_rng(2026)
X = np.column_stack([rng.normal(5, 2, 30), rng.normal(8, 3, 30)])
mu0 = np.array([5.0, 8.0])
n, p = X.shape
d = X.mean(axis=0) - mu0
S = np.cov(X, rowvar=False, ddof=1)
T2 = n * d @ np.linalg.solve(S, d)
Fstat = (n-p)/(p*(n-1))*T2
p_value = f.sf(Fstat, p, n-p)
print(f"T2={T2:.6f}, F={Fstat:.6f}, p-value={p_value:.6f}")
