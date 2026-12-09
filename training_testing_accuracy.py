
import matplotlib.pyplot as plt
import numpy as np

models = ['Majority-Class\nBaseline',
          'Logistic\nRegression',
          'Random\nForest']

train_accuracy = [
    baseline.score(X_train, y_train) * 100,
    lr_model.score(X_train, y_train) * 100,
    rf_model.score(X_train, y_train) * 100
]

test_accuracy = [
    baseline.score(X_test, y_test) * 100,
    lr_model.score(X_test, y_test) * 100,
    rf_model.score(X_test, y_test) * 100
]

x = np.arange(len(models))
width = 0.32

fig, ax = plt.subplots(figsize=(8, 5))

train_bars = ax.bar(
    x - width/2, train_accuracy, width,
    label='Training accuracy'
)

test_bars = ax.bar(
    x + width/2, test_accuracy, width,
    label='Testing accuracy'
)

ax.axhline(
    50, linestyle='--', color='gray',
    linewidth=1, label='50% reference'
)

ax.bar_label(train_bars, fmt='%.2f%%', padding=3)
ax.bar_label(test_bars, fmt='%.2f%%', padding=3)

ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 100)
ax.set_ylabel('Accuracy (%)')
ax.set_title('NVDA Next-Day Direction Prediction')
ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig(
    'training_testing_accuracy.png',
    dpi=300, bbox_inches='tight'
)
plt.show()
