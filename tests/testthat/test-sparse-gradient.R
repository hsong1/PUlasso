test_that("sparse stochastic fits agree with dense fits", {
  set.seed(24)
  X <- matrix(rnorm(160), nrow = 40)
  X[abs(X) < 0.8] <- 0
  sparse_X <- Matrix::Matrix(X, sparse = TRUE)
  z <- rep(c(1, 0), each = 20)

  for (group in list(1:4, c(1, 1, 2, 3))) {
    for (method in c("SGD", "SVRG", "SAG")) {
      fit <- function(x) {
        set.seed(42)
        grpPUlasso(
          X = x, z = z, py1 = 0.4, group = group,
          initial_coef = c(-0.4, 0.8, -0.5, 0.2, 0.6),
          lambda = c(0.03, 0.01), method = method,
          stepSize = 0.01, batchSize = 3, maxit = 60, eps = 0
        )
      }
      dense_fit <- fit(X)
      sparse_fit <- fit(sparse_X)
      expect_equal(sparse_fit$coef, dense_fit$coef, tolerance = 1e-8)
      expect_equal(sparse_fit$deviance, dense_fit$deviance, tolerance = 1e-8)
    }
  }
})
