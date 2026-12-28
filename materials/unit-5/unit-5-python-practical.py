# Unit V: PCA, LDA, Factor Analysis and Hierarchical Clustering
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import confusion_matrix, silhouette_score

rng=np.random.default_rng(2026); n=150
x1=rng.normal(size=n); x2=.6*x1+rng.normal(size=n); x3=rng.normal(size=n)
y=np.where(x1+.4*x2>0, "A", "B")
X=pd.DataFrame({"x1":x1,"x2":x2,"x3":x3})
Xs=StandardScaler().fit_transform(X)
pca=PCA().fit(Xs)
print(pca.explained_variance_ratio_, pca.components_)
lda=LinearDiscriminantAnalysis().fit(Xs,y)
print(confusion_matrix(y, lda.predict(Xs))) # resubstitution only
fa=FactorAnalysis(n_components=2, random_state=2026).fit(Xs)
print(fa.components_.T)
labels=AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(Xs)
print(np.bincount(labels), silhouette_score(Xs,labels))
