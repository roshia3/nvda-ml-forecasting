from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

# Create and train the baseline model
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

# Generate predictions
baseline_pred = baseline.predict(X_test)

# Calculate accuracy
baseline_acc = accuracy_score(y_test, baseline_pred)

print("Majority-Class Baseline Accuracy:",
      round(baseline_acc * 100, 2), "%")

print("\nTraining class distribution:")
print(y_train.value_counts(normalize=True))
