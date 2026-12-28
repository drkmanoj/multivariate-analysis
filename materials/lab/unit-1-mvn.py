# UNIT I | Multivariate normal distribution (MVN)
# pip install numpy scipy matplotlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
rng = np.random.default_rng(2027)
mu = np.array([0.0, 0.0])
Sigma = np.array([[1.0, 0.7], [0.7, 1.5]])
assert np.all(np.linalg.eigvalsh(Sigma) > 0), "Covariance matrix must be positive definite"
X = rng.multivariate_normal(mu, Sigma, size=1000)
a = np.array([2.0, -1.0])
print("Sample mean:\n", X.mean(axis=0))
print("Sample covariance:\n", np.cov(X, rowvar=False))
print("Correlation:\n", np.corrcoef(X, rowvar=False))
print("Theoretical E(a'X):", a @ mu)
print("Theoretical Var(a'X):", a @ Sigma @ a)
plt.scatter(X[:,0], X[:,1], s=12, alpha=.35)
plt.xlabel("X1"); plt.ylabel("X2"); plt.title("Simulated bivariate normal data")
plt.axis("equal"); plt.show()
