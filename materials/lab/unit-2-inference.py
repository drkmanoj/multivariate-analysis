# UNIT II | Sampling from MVN, MLEs and known-covariance mean test
# pip install numpy scipy
import numpy as np
from scipy.stats import chi2
rng=np.random.default_rng(2027)
mu=np.array([10.,20.]); Sigma=np.array([[4.,1.2],[1.2,9.]])
X=rng.multivariate_normal(mu,Sigma,size=80)
n,p=X.shape; xbar=X.mean(axis=0)
centered=X-xbar
S_mle=centered.T@centered/n
S_unbiased=np.cov(X,rowvar=False,ddof=1)
print("Sample mean:",xbar)
print("MLE covariance (n denominator):\n",S_mle)
print("Unbiased covariance (n-1 denominator):\n",S_unbiased)
mu0=np.array([10.,20.])
d=xbar-mu0
Q=n*d@np.linalg.solve(Sigma,d)
p_value=chi2.sf(Q,df=p)
print(f"Known-Sigma chi-square statistic={Q:.4f}; p-value={p_value:.4f}")
