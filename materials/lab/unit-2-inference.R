# UNIT II | Sampling from MVN, MLEs and inference for mean vector
# install.packages("MASS") if required
set.seed(2027)
mu <- c(10, 20)
Sigma <- matrix(c(4, 1.2, 1.2, 9), 2)
X <- MASS::mvrnorm(80, mu, Sigma)
n <- nrow(X); p <- ncol(X)
xbar <- colMeans(X)
S_mle <- crossprod(sweep(X, 2, xbar, "-")) / n # MLE covariance (divisor n)
S_unbiased <- cov(X)                     # divisor n-1
cat("n =", n, " p =", p, "\nMean estimate:\n"); print(xbar)
cat("MLE covariance (denominator n):\n"); print(S_mle)
cat("Unbiased sample covariance (n-1):\n"); print(S_unbiased)
# Known covariance: under H0, n*(xbar-mu0)'Sigma^-1(xbar-mu0) ~ chi-square_p
mu0 <- c(10, 20)
Q <- n * drop(t(xbar-mu0) %*% solve(Sigma) %*% (xbar-mu0))
p_value <- pchisq(Q, df=p, lower.tail=FALSE)
cat("Known-Sigma chi-square statistic:", Q, " p-value:", p_value, "\n")
