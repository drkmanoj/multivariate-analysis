# Unit I: Multivariate Normal Distribution
import numpy as np
rng = np.random.default_rng(123)
mu = np.array([2.0, 3.0])
Sigma = np.array([[4.0, 1.0], [1.0, 9.0]])
X = rng.multivariate_normal(mu, Sigma, size=5000)
print("Sample mean:", X.mean(axis=0))
print("Sample covariance:\n", np.cov(X, rowvar=False))
y = 2 * X[:, 0] - X[:, 1]
print("Mean of Y:", y.mean())  # theoretical mean = 1
print("Variance of Y:", y.var(ddof=1))  # theoretical variance = 21
