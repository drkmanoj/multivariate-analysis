# UNIT V | PCA and hierarchical clustering
# pip install numpy scipy matplotlib scikit-learn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
rng=np.random.default_rng(2027)
X=np.vstack([rng.normal(loc,0.7,size=(30,3)) for loc in ([0,0,0],[3,2,1],[-2,3,2])])
Z=StandardScaler().fit_transform(X)
pca=PCA().fit(Z); scores=pca.transform(Z)
print("Explained variance ratio:",np.round(pca.explained_variance_ratio_,4))
plt.scatter(scores[:,0],scores[:,1],s=22,alpha=.7)
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("PCA score plot"); plt.show()
L=linkage(Z,method="ward",metric="euclidean")
dendrogram(L,no_labels=True); plt.title("Hierarchical clustering: Ward method"); plt.xlabel("Observations"); plt.ylabel("Merge distance"); plt.show()
labels=fcluster(L,t=3,criterion="maxclust")
print("Cluster sizes:",np.unique(labels,return_counts=True)[1])
