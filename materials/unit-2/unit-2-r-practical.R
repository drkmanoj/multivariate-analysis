# Unit II: Sampling and estimation for a multivariate normal population
# Requires MASS (normally installed with R distributions)
set.seed(2026)
mu <- c(2, 3)
Sigma <- matrix(c(4, 1, 1, 9), nrow = 2)
n <- 100
X <- MASS::mvrnorm(n, mu = mu, Sigma = Sigma)

# Sample mean, unbiased covariance, and covariance MLE
xbar <- colMeans(X)
S <- cov(X)
Sigma_MLE <- (n - 1) / n * S

# Test H0: mu = mu0 when the population covariance is known
mu0 <- c(2, 3)
d <- xbar - mu0
Q <- as.numeric(n * t(d) %*% solve(Sigma, d))
p_value <- pchisq(Q, df = length(mu), lower.tail = FALSE)

print(xbar)
print(S)
print(Sigma_MLE)
print(c(chi_square = Q, p_value = p_value))
