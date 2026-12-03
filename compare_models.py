import matplotlib.pyplot as plt

models = [
    "Majority-Class\nBaseline",
    "Logistic\nRegression",
    "Random\nForest"
]

accuracies = [
    baseline_acc * 100,
    lr_acc * 100,
    rf_acc * 100
]

plt.figure(figsize=(8, 5))

bars = plt.bar(models, accuracies)

# Add accuracy labels above bars
for bar, acc in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{acc:.2f}%",
        ha="center"
    )

plt.axhline(
    y=50,
    linestyle="--",
    label="50% Reference"
)

plt.title("NVDA Next-Day Direction Prediction")
plt.ylabel("Testing Accuracy (%)")
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

# Save visualization
plt.savefig("model_comparison.png", dpi=300)
plt.show()
  
