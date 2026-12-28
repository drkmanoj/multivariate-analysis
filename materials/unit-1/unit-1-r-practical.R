# Unit I: Multivariate Normal Distribution
# install.packages("MASS") # run once if required
set.seed(123)
mu <- c(2, 3)
Sigma <- matrix(c(4, 1, 1, 9), nrow = 2)
X <- MASS::mvrnorm(n = 5000, mu = mu, Sigma = Sigma)
colMeans(X)
cov(X)
y <- 2 * X[, 1] - X[, 2]
mean(y) # theoretical mean = 1
var(y)  # theoretical variance = 21
