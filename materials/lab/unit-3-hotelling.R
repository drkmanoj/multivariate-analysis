# UNIT III | Hotelling's one-sample T-squared and Mahalanobis distance
set.seed(2027)
X <- matrix(rnorm(40*2), ncol=2) %*% chol(matrix(c(1,.6,.6,1.5),2))
mu0 <- c(0,0); n <- nrow(X); p <- ncol(X)
xbar <- colMeans(X); S <- cov(X)
T2 <- n * drop(t(xbar-mu0) %*% solve(S) %*% (xbar-mu0))
Fstat <- (n-p)/(p*(n-1))*T2
pval <- pf(Fstat, df1=p, df2=n-p, lower.tail=FALSE)
cat("Hotelling T^2:",T2,"\nEquivalent F:",Fstat," p-value:",pval,"\n")
# Squared Mahalanobis distances from sample centroid
d2 <- mahalanobis(X, center=xbar, cov=S)
cat("First six squared Mahalanobis distances:\n"); print(head(d2))
