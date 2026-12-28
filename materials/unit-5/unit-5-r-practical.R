# Unit V: PCA, LDA, Factor Analysis and Hierarchical Clustering
set.seed(2026)
n <- 150
x1 <- rnorm(n); x2 <- 0.6*x1 + rnorm(n); x3 <- rnorm(n)
group <- factor(ifelse(x1 + 0.4*x2 > 0, "A", "B"))
dat <- data.frame(group, x1, x2, x3)

pca <- prcomp(dat[,2:4], center=TRUE, scale.=TRUE)
summary(pca); pca$rotation

library(MASS)
lda_fit <- lda(group ~ x1+x2+x3, data=dat)
pred <- predict(lda_fit)$class
table(Observed=group, Predicted=pred)

fa_fit <- factanal(dat[,2:4], factors=2, rotation="varimax")
print(fa_fit$loadings)

Z <- scale(dat[,2:4])
hc <- hclust(dist(Z), method="ward.D2")
plot(hc); cutree(hc, k=2)
