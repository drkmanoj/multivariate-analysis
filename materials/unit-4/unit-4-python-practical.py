# Unit IV: covariance, generalized variance and correlation tests
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
rng = np.random.default_rng(2026)
n = 80
x1 = rng.normal(size=n)
x2 = 0.45*x1 + rng.normal(size=n)
y = 0.35*x1 + 0.30*x2 + rng.normal(size=n)
X = pd.DataFrame({'y':y,'x1':x1,'x2':x2})
S = X.cov()
print('Covariance matrix:\n',S)
print('Generalized variance |S|:',np.linalg.det(S))
print('Simple correlation:',stats.pearsonr(x1,y))
r_yx1=np.corrcoef(y,x1)[0,1]; r_yx2=np.corrcoef(y,x2)[0,1]; r_x1x2=np.corrcoef(x1,x2)[0,1]
rp=(r_yx1-r_yx2*r_x1x2)/np.sqrt((1-r_yx2**2)*(1-r_x1x2**2))
tp=rp*np.sqrt((n-3)/(1-rp**2))
print('Partial r:',rp,'t:',tp,'df:',n-3)
model=sm.OLS(y,sm.add_constant(np.column_stack([x1,x2]))).fit()
print('Multiple R:',np.sqrt(model.rsquared),'R2:',model.rsquared,'F:',model.fvalue,'p:',model.f_pvalue)
