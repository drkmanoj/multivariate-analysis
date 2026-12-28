"""Unit II: Sampling and estimation for a multivariate normal population."""
import numpy as np
from scipy.stats import chi2

rng = np.random.default_rng(2026)
mu = np.array([2.0, 3.0])
Sigma = np.array([[4.0, 1.0], [1.0, 9.0]])
n = 100
X = rng.multivariate_normal(mu, Sigma, size=n)

xbar = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
Sigma_mle = ((n - 1) / n) * S

# Known-covariance test of H0: mu = mu0
mu0 = np.array([2.0, 3.0])
d = xbar - mu0
Q = n * d @ np.linalg.solve(Sigma, d)
p_value = chi2.sf(Q, df=len(mu))

print("Sample mean:", xbar)
print("Unbiased sample covariance:\n", S)
print("Covariance MLE:\n", Sigma_mle)
print("Chi-square statistic:", Q)
print("P-value:", p_value)
