import matplotlib.pyplot as plt

folds = [1, 2, 3, 4, 5]

baseline_scores = [55.5, 49.5, 52.5, 55.5, 57.0]
lr_scores = [55.5, 51.0, 51.0, 55.0, 56.0]
rf_scores = [54.5, 53.5, 51.0, 57.5, 52.5]

plt.figure(figsize=(9, 5))

plt.plot(folds, baseline_scores, marker="o",
         label="Majority-Class Baseline")

plt.plot(folds, lr_scores, marker="o",
         label="Logistic Regression")

plt.plot(folds, rf_scores, marker="o",
         label="Random Forest")

plt.xlabel("Validation Fold")
plt.ylabel("Accuracy (%)")
plt.title("Time-Series Cross-Validation Performance")
plt.xticks(folds)
plt.ylim(45, 60)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("cross_validation.png", dpi=300,
            bbox_inches="tight")

plt.show()
