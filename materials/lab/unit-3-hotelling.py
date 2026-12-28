# UNIT III | Hotelling's one-sample T-squared and Mahalanobis distance
# pip install numpy scipy
import numpy as np
from scipy.stats import f
rng=np.random.default_rng(2027)
Sigma=np.array([[1.,.6],[.6,1.5]])
X=rng.multivariate_normal([0,0],Sigma,size=40)
n,p=X.shape; mu0=np.zeros(p); xbar=X.mean(axis=0); S=np.cov(X,rowvar=False)
d=xbar-mu0
T2=n*d@np.linalg.solve(S,d)
Fstat=(n-p)/(p*(n-1))*T2
print(f"T^2={T2:.4f}; equivalent F({p},{n-p})={Fstat:.4f}; p={f.sf(Fstat,p,n-p):.4f}")
centered=X-xbar
D2=np.einsum('ij,jk,ik->i',centered,np.linalg.inv(S),centered)
print("First six squared Mahalanobis distances:",np.round(D2[:6],4))
