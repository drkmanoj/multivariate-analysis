# UNIT IV | Sample covariance, correlation and tests of correlation
set.seed(2027)
X <- MASS::mvrnorm(100, mu=c(0,0), Sigma=matrix(c(1,.45,.45,1),2))
cat("Sample covariance matrix:\n"); print(cov(X))
r <- cor(X[,1],X[,2]); n <- nrow(X)
t_stat <- r * sqrt((n-2)/(1-r^2))
p_value <- 2*pt(-abs(t_stat), df=n-2)
cat("Pearson r =",r," t =",t_stat," p-value =",p_value,"\n")
# Wishart sampling: (n-1)S is Wishart_p(Sigma, n-1) under MVN sampling.
cat("Check dimensions: n =",n,"; degrees of freedom for (n-1)S =",n-1,"\n")
