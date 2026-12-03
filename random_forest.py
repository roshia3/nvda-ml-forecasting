from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train)

# Generate predictions
rf_pred = rf_model.predict(X_test)

# Calculate accuracy
rf_acc = accuracy_score(y_test, rf_pred)

print("Random Forest Training Accuracy:",
      round(rf_model.score(X_train, y_train) * 100, 2), "%")

print("Random Forest Testing Accuracy:",
      round(rf_acc * 100, 2), "%")
