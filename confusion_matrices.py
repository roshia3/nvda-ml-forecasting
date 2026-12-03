from sklearn.metrics import ConfusionMatrixDisplay

predictions = [
    ("Majority-Class Baseline", baseline_pred),
    ("Logistic Regression", lr_pred),
    ("Random Forest", rf_pred)
]

for name, pred in predictions:

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        pred,
        labels=[0, 1],
        display_labels=["Not Up", "Up"],
        cmap="Blues",
        colorbar=False
    )

    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(filename + "_confusion_matrix.png",
                dpi=300)

    plt.show()
