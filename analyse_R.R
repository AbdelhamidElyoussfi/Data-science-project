# Les mêmes observations et les mêmes modèles que dans Python.
# Exécution : Rscript analyse_R.R
train <- read.csv('train.csv')
test <- read.csv('test.csv')
modeles <- list(
  sp500 = 'SP500_ret', rate = 'dUS10Y', vix = 'dVIX',
  sp500_rate = c('SP500_ret', 'dUS10Y'),
  sp500_vix = c('SP500_ret', 'dVIX'),
  rate_vix = c('dUS10Y', 'dVIX'),
  full = c('SP500_ret', 'dUS10Y', 'dVIX'))

metriques <- function(y, p) {
  c(MAE = mean(abs(y - p)), RMSE = sqrt(mean((y - p)^2)),
    R2 = 1 - sum((y - p)^2) / sum((y - mean(y))^2))
}
ecrire <- function(tableau, nom) {
  write.csv(tableau, file.path('results', nom), row.names = FALSE)
}

# Validation interne : 96 mois au départ, puis 57 estimations successives.
validation <- list()
for (nom in names(modeles)) {
  formule <- reformulate(modeles[[nom]], response = 'VZ_ret')
  predictions <- c()
  for (t in 97:nrow(train)) {
    m <- lm(formule, data = train[1:(t - 1), ])
    predictions <- c(predictions, unname(predict(m, newdata = train[t, , drop = FALSE])))
  }
  validation[[nom]] <- data.frame(model = nom, p = length(modeles[[nom]]),
    as.list(metriques(train$VZ_ret[97:nrow(train)], predictions)))
}
validation <- do.call(rbind, validation)
validation <- validation[order(validation$RMSE, validation$p, validation$model), ]
retenu <- validation$model[1]
ecrire(validation, 'validation_R.csv')
ecrire(data.frame(selected = retenu), 'selection_R.csv')

# Estimation finale et test : aucun choix n'est fait à partir de ces erreurs.
resultats <- list()
predictions <- list()
coefficients <- list()
for (nom in names(modeles)) {
  m <- lm(reformulate(modeles[[nom]], response = 'VZ_ret'), data = train)
  p <- unname(predict(m, newdata = test))
  resultats[[nom]] <- data.frame(model = nom, as.list(metriques(test$VZ_ret, p)))
  predictions[[nom]] <- data.frame(Date = test$Date, model = nom,
                                   observed = test$VZ_ret, predicted = p)
  s <- summary(m)$coefficients
  termes <- rownames(s)
  termes[termes == '(Intercept)'] <- 'const'
  ci <- confint(m)
  coefficients[[nom]] <- data.frame(model = nom, term = termes, coef = s[, 1],
    std_error = s[, 2], p_value = s[, 4], ci_low = ci[, 1], ci_high = ci[, 2])
  if (nom == retenu) {
    modele_retenu <- m
    pi <- predict(m, newdata = test, interval = 'prediction', level = 0.95)
    ecrire(data.frame(Date = test$Date, observed = test$VZ_ret, predicted = pi[, 'fit'],
      pi_low = pi[, 'lwr'], pi_high = pi[, 'upr']), 'predictions_selected_R.csv')
  }
}
for (nom in c('mean', 'zero')) {
  valeur <- if (nom == 'mean') mean(train$VZ_ret) else 0
  p <- rep(valeur, nrow(test))
  resultats[[nom]] <- data.frame(model = nom, as.list(metriques(test$VZ_ret, p)))
  predictions[[nom]] <- data.frame(Date = test$Date, model = nom,
                                   observed = test$VZ_ret, predicted = p)
}
ecrire(do.call(rbind, resultats), 'test_metrics_R.csv')
ecrire(do.call(rbind, predictions), 'predictions_all_R.csv')
ecrire(do.call(rbind, coefficients), 'coefficients_R.csv')

# Deux contrôles de résidus directement disponibles dans R de base.
e <- residuals(modele_retenu)
sw <- shapiro.test(e)
lb <- Box.test(e, lag = 12, type = 'Ljung-Box')
ecrire(data.frame(Shapiro_stat = unname(sw$statistic), Shapiro_p = sw$p.value,
  LB12_stat = unname(lb$statistic), LB12_p = lb$p.value), 'diagnostics_R.csv')
cat('Modèle retenu dans R :', retenu, '\n')
print(do.call(rbind, resultats), row.names = FALSE)
