# Paquetes (descomenta si te faltan)
# install.packages(c("mlbench", "ggplot2", "dplyr", "tidyr"))

library(mlbench)
library(ggplot2)
library(dplyr)
library(tidyr)

set.seed(123)

# 1) Cargar datos
data(PimaIndiansDiabetes)
df <- PimaIndiansDiabetes

# Asegurar que la variable respuesta es factor con niveles "neg","pos"
df$diabetes <- factor(df$diabetes, levels = c("neg","pos"))

# 2) Split estratificado 80/20
train_idx <- unlist(tapply(seq_len(nrow(df)), df$diabetes, function(ix){
  sample(ix, size = floor(0.8 * length(ix)))
}))
train <- df[train_idx, ]
test  <- df[-train_idx, ]

Xtrain <- train %>% select(-diabetes)
ytrain <- train$diabetes

Xtest  <- test %>% select(-diabetes)
ytest  <- test$diabetes

# 3) Entrenar Naive Bayes Gaussiano (cálculo de medias, sd y priors)
fit_nb_gaussian <- function(X, y){
  classes <- levels(y)
  priors <- as.numeric(table(y) / length(y))
  names(priors) <- classes
  
  stats <- lapply(classes, function(cl){
    Xc <- X[y == cl, , drop = FALSE]
    mu <- sapply(Xc, mean, na.rm = TRUE)
    sdv <- sapply(Xc, sd,   na.rm = TRUE)
    # evitar sd = 0
    sdv[sdv == 0 | is.na(sdv)] <- 1e-6
    list(mean = mu, sd = sdv)
  })
  names(stats) <- classes
  list(priors = priors, stats = stats, features = colnames(X))
}

model <- fit_nb_gaussian(Xtrain, ytrain)

# 4) Log-verosimilitudes y diferencia de log-post (pos - neg)
logdiff_pos_neg <- function(model, X){
  feats <- model$features
  stopifnot(all(feats %in% colnames(X)))
  X <- X[, feats, drop = FALSE]
  
  lp <- rep(log(model$priors["pos"]), nrow(X))
  ln <- rep(log(model$priors["neg"]), nrow(X))
  
  # sumar log-densidades por variable
  for (j in feats){
    mu_p <- model$stats$pos$mean[j]; sd_p <- model$stats$pos$sd[j]
    mu_n <- model$stats$neg$mean[j]; sd_n <- model$stats$neg$sd[j]
    xj <- X[[j]]
    lp <- lp + dnorm(xj, mean = mu_p, sd = sd_p, log = TRUE)
    ln <- ln + dnorm(xj, mean = mu_n, sd = sd_n, log = TRUE)
  }
  # diferencia: log P(pos|x) - log P(neg|x)
  lp - ln
}

logd <- logdiff_pos_neg(model, Xtest)

# 5) Predicción por umbral epsilon: pos si logd > eps, si no neg
predict_with_eps <- function(logd, eps){
  ifelse(logd > eps, "pos", "neg")
}

# 6) Métricas desde la matriz de confusión
metrics_from_pred <- function(y_true, y_pred){
  y_true <- factor(y_true, levels = c("neg","pos"))
  y_pred <- factor(y_pred, levels = c("neg","pos"))
  tp <- sum(y_true == "pos" & y_pred == "pos")
  tn <- sum(y_true == "neg" & y_pred == "neg")
  fp <- sum(y_true == "neg" & y_pred == "pos")
  fn <- sum(y_true == "pos" & y_pred == "neg")
  acc <- (tp + tn) / (tp + tn + fp + fn)
  prec <- ifelse(tp + fp == 0, NA_real_, tp / (tp + fp))
  rec  <- ifelse(tp + fn == 0, NA_real_, tp / (tp + fn)) # sensibilidad
  spec <- ifelse(tn + fp == 0, NA_real_, tn / (tn + fp)) # especificidad
  data.frame(accuracy = acc, precision = prec, recall = rec, specificity = spec)
}

# 7) Barrido de ϵ en [-3, 3] con al menos 100 puntos
eps_grid <- seq(-3, 3, length.out = 150)

res <- lapply(eps_grid, function(eps){
  pred <- predict_with_eps(logd, eps)
  m <- metrics_from_pred(ytest, pred)
  cbind(eps = eps, m)
})
res <- bind_rows(res)

# 8) Grafico de métricas vs epsilon
res_long <- res %>%
  pivot_longer(cols = c(accuracy, precision, recall, specificity),
               names_to = "metric", values_to = "value")

ggplot(res_long, aes(x = eps, y = value, linetype = metric)) +
  geom_line(size = 1) +
  labs(title = "Evolución de métricas según umbral (ε)",
       x = expression(epsilon),
       y = "valor métrica",
       linetype = "Métrica") +
  theme_minimal()

# 9) (Opcional) Elegir un epsilon "simple" por algún criterio, p.ej. maximizar (recall + specificity)
res$youden <- res$recall + res$specificity - 1
best <- res[which.max(res$youden), , drop = FALSE]
print(best)

# Predicciones finales con ese epsilon (si quieres)
eps_star <- best$eps[1]
yhat <- factor(predict_with_eps(logd, eps_star), levels = c("neg","pos"))
final_conf <- table(Real = ytest, Pred = yhat)
print(final_conf)
