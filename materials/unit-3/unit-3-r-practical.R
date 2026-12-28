# Unit III: One-sample Hotelling T-squared test
set.seed(2026)
X <- cbind(x1 = rnorm(30, 5, 2), x2 = rnorm(30, 8, 3))
mu0 <- c(5, 8)
n <- nrow(X); p <- ncol(X)
d <- colMeans(X) - mu0
S <- cov(X)
T2 <- as.numeric(n * t(d) %*% solve(S, d))
Fstat <- (n-p)/(p*(n-1))*T2
p_value <- pf(Fstat, p, n-p, lower.tail=FALSE)
cat("T2 =", T2, "\nF =", Fstat, "\np-value =", p_value, "\n")
