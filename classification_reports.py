from sklearn.metrics import classification_report

for name, pred in predictions:

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print(classification_report(
        y_test,
        pred,
        labels=[0, 1],
        target_names=["Not Up", "Up"],
        zero_division=0
    ))
