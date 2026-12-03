from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import cross_val_score

# Create chronological cross-validation splits
tscv = TimeSeriesSplit(n_splits=5, gap=1)

# Evaluate each model using training data only
models_cv = [
    ("Majority-Class Baseline", baseline),
    ("Logistic Regression", lr_model),
    ("Random Forest", rf_model)
]

for name, model in models_cv:

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=tscv,
        scoring="accuracy"
    )

    print("\n" + name)
    print("Fold accuracies:", (scores * 100).round(2))
    print("Mean accuracy:", round(scores.mean() * 100, 2), "%")
    print("Standard deviation:", round(scores.std() * 100, 2),
          "percentage points")
