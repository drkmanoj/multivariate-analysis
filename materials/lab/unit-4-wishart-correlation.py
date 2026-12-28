# UNIT IV | Sample covariance, correlation and test of zero correlation
# pip install numpy scipy
import numpy as np
from scipy.stats import t
rng=np.random.default_rng(2027)
Sigma=np.array([[1.,.45],[.45,1.]])
X=rng.multivariate_normal([0.,0.],Sigma,size=100)
S=np.cov(X,rowvar=False,ddof=1); R=np.corrcoef(X,rowvar=False)
r=R[0,1]; n=len(X)
t_stat=r*np.sqrt((n-2)/(1-r*r))
p_value=2*t.sf(abs(t_stat),df=n-2)
print("Sample covariance matrix:\n",S)
print("Correlation matrix:\n",R)
print(f"Pearson r={r:.4f}; t({n-2})={t_stat:.4f}; two-sided p={p_value:.4f}")
print(f"For MVN sampling, (n-1)S has Wishart degrees of freedom {n-1}.")
