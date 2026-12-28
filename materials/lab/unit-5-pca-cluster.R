# UNIT V | PCA, Fisher discriminant illustration and hierarchical clustering
# Dataset is simulated and reproducible.
set.seed(2027)
X <- scale(cbind(A=rnorm(90), B=0.8*rnorm(90)+0.6*rnorm(90), C=rnorm(90)))
pc <- prcomp(X, center=TRUE, scale.=TRUE)
cat("PCA standard deviations:\n"); print(pc$sdev)
cat("Proportion variance explained:\n"); print(summary(pc)$importance[2,])
plot(pc$x[,1:2], col=rep(1:3, each=30), pch=19, xlab="PC1", ylab="PC2", main="PCA scores (simulated groups)")
# Hierarchical clustering using Euclidean distance and Ward's method
d <- dist(X); hc <- hclust(d, method="ward.D2")
plot(hc, main="Hierarchical clustering: Ward.D2", xlab="Observations", sub="Simulated data")
clusters <- cutree(hc, k=3)
cat("Cluster sizes for k=3:\n"); print(table(clusters))
