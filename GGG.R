library(tidyverse)
library(tidymodels)
library(readr)

test <- read_csv("test.csv/test.csv")
train <- read_csv("train.csv/train.csv")

glimpse(train)

train <- train %>%
  mutate(
    bone2 = bone_length^2,
    rot2 = rotting_flesh^2,
    hair2 = hair_length^2
  )

test <- test %>%
  mutate(
    bone2 = bone_length^2,
    rot2 = rotting_flesh^2,
    hair2 = hair_length^2
  )


# --- Preprocessing recipe ---
creature_recipe <- recipe(type ~ bone_length + rotting_flesh + hair_length + has_soul + color +
                            bone2 + rot2 + hair2,
                          data = train) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors())



# --- Random Forest model ---
rf_model <- rand_forest(
  mode = "classification",
  trees = 500,
  min_n = tune()     # we'll tune this
) %>%
  set_engine("ranger")

# --- Workflow ---
rf_workflow <- workflow() %>%
  add_recipe(creature_recipe) %>%
  add_model(rf_model)

# --- Cross-validation splits ---
set.seed(4)
cv_splits <- vfold_cv(train, v = 10)

# --- Grid for tuning ---
rf_grid <- grid_regular(min_n(range = c(2, 10)), levels = 5)

# --- Tune hyperparameters ---
tune_results <- tune_grid(
  rf_workflow,
  resamples = cv_splits,
  grid = rf_grid,
  metrics = metric_set(accuracy)
)

# --- Best parameters ---
best_params <- select_best(tune_results, metric = "accuracy")

# --- Final model ---
final_rf <- finalize_model(rf_model, best_params)

final_workflow <- workflow() %>%
  add_recipe(creature_recipe) %>%
  add_model(final_rf)

# --- Fit final model on full training data ---
final_fit <- fit(final_workflow, data = train)

# --- Make predictions ---
pred_labels <- predict(final_fit, test, type = "class")

# --- Combine with 'id' column ---
submission <- tibble(
  id = test$id,
  type = pred_labels$.pred_class   # extract the predicted class
)

# --- Save as CSV ---
write_csv(submission, "submission_rf_poly.csv")




