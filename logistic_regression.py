from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Create Logistic Regression pipeline
lr_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Train the model
lr_model.fit(X_train, y_train)

# Generate predictions
lr_pred = lr_model.predict(X_test)

# Calculate accuracy
lr_acc = accuracy_score(y_test, lr_pred)

print("Logistic Regression Training Accuracy:",
      round(lr_model.score(X_train, y_train) * 100, 2), "%")

print("Logistic Regression Testing Accuracy:",
      round(lr_acc * 100, 2), "%")
  
