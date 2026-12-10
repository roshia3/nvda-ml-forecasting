# Can Machine Learning Predict the Stock Market?

### A controlled comparison of a linear baseline vs. a nonlinear ensemble for next-day NVDA direction

![Python](https://img.shields.io/badge/Python-3.13.18-blue)
![Colab](https://img.shields.io/badge/Google%20Colab-ready-orange)
![Status](https://img.shields.io/badge/status-completed-brightgreen)

**Author:** Roshia Dutta · University of Washington

---

## Research Question

> Does a more flexible model (Random Forest) predict next-day stock direction better than a simple linear model (Logistic Regression), and does either beat a trivial baseline?

---

## Why This Is Worth Studying

Stock prediction is a well-studied problem, so the goal here is **not** to claim a market-beating model. The value is in **how carefully the question is tested**.

- **Tests a real theory.** The Efficient Market Hypothesis (Fama, 1970) says short-term price moves should be very hard to predict. This project gives an empirical check on that claim for a high-profile, AI-driven stock (NVDA).
- **Isolates model complexity.** Both models get the *same* data, features, and split. The only thing that changes is the model, so any difference comes from added complexity.
- **Uses a "do-nothing" baseline.** A majority-class `DummyClassifier` shows whether either model learned anything. Many stock-prediction projects skip this, and it makes high accuracy look better than it is.
- **Avoids common mistakes.** Time-series data needs extra care (see [Methodology](#-methodology)).
- **Any outcome is a valid result.** RF wins, LR wins, a tie, or neither beats the baseline all say something real about the problem.

This sits between theory (Fama) and heavy deep-learning work (Fischer & Krauss, 2018). It asks whether simple, interpretable models are enough, or whether complexity actually helps.

---

## Data

| Item | Detail |
|---|---|
| Source | Yahoo Finance via `yfinance` |
| Ticker | NVDA (NVIDIA) |
| Period | Jan 2020 – Dec 2025 |
| Frequency | Daily |
| Raw fields | Open, High, Low, Close, Volume |
| Price Adjustment | Adjusted for stock splits and dividends |
| Processed Observations | 1,502 |
| Training Observations | 1,200 |
| Testing Observations | 301 |
| Boundary Gap | 1 observation |
| Number of Input Features | 4 |
| Prediction Target | Next-day stock price direction |

### Dataset Availability

Both datasets are included directly in this repository:

- [Original Dataset](NVDA_raw_data.csv)
- [Processed Dataset](NVDA_processed_data.csv)

The datasets are sufficiently small to be included in the
software package. No external data storage is required.

---

## Why These Two Models?

### Logistic Regression: the simple baseline

**What it is:** A model that takes a weighted sum of the features (return, volume, momentum, volatility) and turns it into a probability that tomorrow is an "up" day. If the probability is above 50%, it predicts UP.

**How it thinks:** Each feature gets one weight, and the effects add up in a straight line. For example, "higher momentum nudges the probability up by this much."

| Strengths | Weaknesses |
|---|---|
| Fast and easy to train | Can only learn **linear** patterns |
| Weights are easy to interpret | Can't capture feature interactions on its own |
| Hard to overfit with only 4 features | May miss more complex behavior |

**Why I chose it:** It is the standard "start simple" model for binary classification. If a straight-line model can't find a signal, that tells us something. It also gives Random Forest a fair, interpretable opponent.

### Random Forest: the flexible challenger

**What it is:** A collection of many decision trees (100 here). Each tree asks a series of yes/no questions about the features, such as "Is volatility above X? Is momentum below Y?", and makes a prediction. The forest takes a **majority vote** across all trees.

**How it thinks:** Each tree trains on a random sample of the data and features, so the trees make different mistakes. Averaging them cancels out much of the noise.

| Strengths | Weaknesses |
|---|---|
| Captures **nonlinear** patterns and interactions | Harder to interpret than logistic regression |
| Needs no feature scaling | Can overfit noisy data, which is a real risk in finance |
| Works well on small tabular data | Doesn't extrapolate beyond training-data patterns |

**Why I chose it:** It is the natural next step up in complexity. Markets might behave differently depending on conditions, for instance "momentum matters only when volatility is low." A linear model can't express that, but a forest can. I limited it to `max_depth=5` to keep it from memorizing noise.

### Why compare them?

Both models see the **same four features and the same split**, so the only difference is how flexible the model is. This setup lets me ask: *does extra flexibility help, or does it just fit noise?*

| | Logistic Regression | Random Forest |
|---|---|---|
| Pattern type | Linear | Nonlinear |
| Interpretability | High | Medium |
| Overfitting risk | Low | Higher |
| Role in this project | Simple baseline | Flexible challenger |

---

## Why NVIDIA (NVDA)?

NVIDIA is a good stress test for prediction models because its price is driven by **several large, changing forces** at once:

- **The 2020 boom.** In 2020, demand for GPUs surged (gaming, data centers) and tech stocks rallied broadly. The start of the dataset captures a sharp market regime change.
- **The AI wave.** NVIDIA's chips became central to training and running AI models, which made the stock a bellwether for AI sentiment.
- **Semiconductor cycles.** Chip stocks swing with supply, demand, and industry-wide cycles, so NVDA is exposed to sector moves as well as company news.
- **Constant news flow.** Earnings, product launches, and macro events produce frequent large moves, so the data is noisy and has real volatility variation.
- **Accessible data.** It is heavily traded with clean, free daily history on Yahoo Finance.

**Why this matters for the research:** The 2020–2025 window includes several distinct market conditions: a pandemic-era rally, a downturn, and the AI surge. If a model finds a real pattern, a volatile stock like this gives it room to show up. If no pattern shows up even here, that is a meaningful result for the Efficient Market Hypothesis.

**Caveat:** NVDA rose strongly over this period, so "up" days may be more common than "down" days. That is why the majority-class baseline is essential. A model that always guesses UP could look good without learning anything.

---

## Features and Target

There are four features, intentionally kept small so results stay easy to interpret:

| Feature | Definition |
|---|---|
| Daily Return | `Close_t / Close_{t-1} − 1` |
| Trading Volume | Shares traded that day |
| 5-Day Momentum | `Close_t / Close_{t-5} − 1` |
| 5-Day Volatility | Rolling std. dev. of daily returns (5 days) |

**Target (binary):**
- `1` → next day's close is **higher** than today's
- `0` → next day's close is **equal or lower**

Tomorrow's price is used *only* to build the label, never as an input.

---

## Models

| Model | Role | Setup |
|---|---|---|
| **Majority-class baseline** | Sanity check | `DummyClassifier` |
| **Logistic Regression** | Simple linear baseline | `StandardScaler` + `LogisticRegression` in a `Pipeline` |
| **Random Forest** | Flexible nonlinear model | `RandomForestClassifier` (100 trees, max depth 5, fixed seed) |

> **A note on wording:** Both models are machine learning algorithms. This project compares a *simple linear statistical baseline* against a *more flexible nonlinear model*. It is not "ML vs. statistics."

---

## Methodology

```
Download data → Build features + labels → Chronological 80/20 split → Train → Evaluate → Visualize
```

Choices made to keep the evaluation honest:

- **Chronological split.** The earliest 80% of days are for training and the latest 20% for testing. No random shuffling, so the model never trains on the future.
- **Boundary gap.** One day is dropped between train and test so the last training label doesn't depend on the first test-period price.
- **No scaler leakage.** `StandardScaler` is fit on training data only.
- **No dummy final label.** The last row is dropped because its "tomorrow" doesn't exist.
- **Identical inputs for every model.** Same features, same split, fixed random seed.

**Metric:** classification accuracy, plus confusion matrices to show *which* mistakes each model makes.

---


## Results

### 1. Model Performance

All three models were evaluated on the same held-out test dataset containing 301 trading-day observations.

| Model | Training Accuracy | Testing Accuracy | Correct Predictions |
|---|---:|---:|---:|
| Majority-class baseline | 54.67% | 52.82% | 159/301 |
| Logistic Regression | 54.50% | **54.15%** | **163/301** |
| Random Forest | **69.92%** | 52.16% | 157/301 |

![Model Comparison](results/model_comparison.png)

Logistic Regression achieved the highest testing accuracy of 54.15%, outperforming the majority-class baseline by 1.33 percentage points and Random Forest by 1.99 percentage points.

However, Logistic Regression correctly predicted only four additional observations compared to the majority-class baseline. This indicates that its improvement in predictive performance was limited.

Random Forest, despite its greater complexity, performed slightly worse than the majority-class baseline on unseen data.

![Training and Testing Accuracy](results/training_testing_accuracy.png)

*Comparison of training and testing accuracies across all three classification models.*

---

### 2. Model Complexity and Generalization

| Model | Training Accuracy | Testing Accuracy | Generalization Gap |
|---|---:|---:|---:|
| Logistic Regression | 54.50% | 54.15% | 0.35 pp |
| Random Forest | 69.92% | 52.16% | 17.76 pp |

*pp = percentage points*

Random Forest achieved substantially higher training accuracy than Logistic Regression but experienced a significant decrease in accuracy when evaluated on unseen data.

This suggests possible overfitting, where the model learns patterns specific to the training dataset that do not generalize well to future observations.

Logistic Regression demonstrated a much smaller generalization gap. However, its relatively low training and testing accuracies indicate limited predictive ability rather than strong generalization alone.

These results suggest that additional model complexity does not necessarily improve predictive performance, particularly when working with noisy financial data.

---

### 3. Classification Performance

Accuracy alone does not fully describe how well a model distinguishes between upward and non-upward stock movements. Confusion matrices and additional classification metrics were used to investigate the prediction behavior of each model.

#### Majority-Class Baseline

![Baseline Confusion Matrix](results/majority-class_baseline_confusion_matrix.png)

The majority-class baseline predicted UP for every observation because upward movements were more common in the training dataset.

#### Logistic Regression

![Logistic Regression Confusion Matrix](results/logistic_regression_confusion_matrix.png)

Logistic Regression strongly favored upward predictions. It correctly identified approximately 98% of actual upward movements but only 5% of non-upward movements.

#### Random Forest

![Random Forest Confusion Matrix](results/random_forest_confusion_matrix.png)

Random Forest demonstrated more balanced prediction behavior, correctly identifying approximately 58% of upward movements and 46% of non-upward movements.

#### Classification Metrics

| Metric | Majority-Class Baseline | Logistic Regression | Random Forest |
|---|---:|---:|---:|
| Not Up Precision | 0.00 | **0.70** | 0.49 |
| Not Up Recall | 0.00 | 0.05 | **0.46** |
| Up Precision | 0.53 | 0.54 | 0.54 |
| Up Recall | 1.00 | 0.98 | 0.58 |
| Macro F1-score | 0.35 | 0.39 | **0.52** |

Although Logistic Regression achieved the highest overall testing accuracy, Random Forest achieved the highest macro F1-score and demonstrated more balanced classification performance.

This highlights the importance of using multiple evaluation metrics rather than relying solely on classification accuracy.

---

### 4. Time-Series Cross-Validation

To investigate whether model performance was consistent across different historical periods, five-fold time-series cross-validation was performed using the training dataset.

An expanding-window approach was used, where each model was trained on earlier observations and validated on subsequent observations. A one-observation boundary gap was maintained to prevent target leakage.

The final test dataset remained separate from cross-validation.

| Fold | Majority-Class Baseline | Logistic Regression | Random Forest |
|---|---:|---:|---:|
| Fold 1 | 55.50% | 55.50% | 54.50% |
| Fold 2 | 49.50% | 51.00% | 53.50% |
| Fold 3 | 52.50% | 51.00% | 51.00% |
| Fold 4 | 55.50% | 55.00% | 57.50% |
| Fold 5 | 57.00% | 56.00% | 52.50% |
| **Mean Accuracy** | **54.00%** | 53.70% | 53.80% |
| Standard Deviation (pp) | 2.68 | 2.23 | 2.18 |

<p align="center">
  <img src="results/cross_validation.png" alt="Time-Series Cross-Validation Performance" width="700">
</p>

<p align="center">
  <em>Figure 5. Model accuracy across five time-series validation folds.</em>
</p>

Neither Logistic Regression nor Random Forest outperformed the majority-class baseline in average cross-validation accuracy.

Although both models occasionally performed better than the baseline in individual validation periods, neither demonstrated a consistent predictive advantage across different historical periods.

---

### Key Findings

- **Model complexity does not guarantee better performance.** Random Forest achieved higher training accuracy but lower testing accuracy than Logistic Regression.

- **More flexible models may be more susceptible to overfitting.** Random Forest exhibited a generalization gap of 17.76 percentage points, compared to only 0.35 percentage points for Logistic Regression.

- **Simple baselines are essential.** Neither trained model consistently outperformed the majority-class baseline across the five validation periods.

- **Evaluation metrics matter.** Logistic Regression achieved the highest testing accuracy, while Random Forest achieved the highest macro F1-score and more balanced classification performance.

- **Historical price and volume features demonstrated limited predictive value in this experiment.** Neither model established a substantial and consistent ability to predict NVIDIA's next-day stock direction.

### Research Conclusion

The objective of this experiment was to investigate whether increasing model complexity improves predictive performance when forecasting short-term stock price movements.

The results suggest that a more complex nonlinear model does not necessarily outperform a simpler statistical model. While Random Forest demonstrated a greater ability to fit historical training data, this improvement did not translate into higher testing accuracy.

These findings highlight the challenges of learning reliable patterns from noisy financial data and the importance of evaluating model generalization, rather than training performance alone.

This experiment does not establish that financial markets are impossible to predict. Instead, it demonstrates the limitations of the selected features and models within the scope of this particular case study.
 
---


---

## Limitations

Stating these up front is part of doing the research properly.

- **One stock, one period.** Results may not generalize to other stocks or market regimes.
- **Small test set.** A gap of a few percentage points may not be statistically meaningful.
- **Accuracy is not profit.** Trading results depend on transaction costs, risk, and the size of returns, not just direction.
- **Only four features.** Chosen for interpretability. Richer features might change the outcome.

---

## Possible Extensions

- Statistical significance testing of the accuracy gap (e.g., McNemar's or a binomial test)
- Walk-forward (rolling window) validation
- Repeat across multiple stocks and sectors
- Add precision/recall, and compare against buy-and-hold returns

---


## Repository Structure

```
nvda-ml-forecasting/
│
├── NVDA_Stock_Prediction.ipynb      # Complete Colab notebook
├── NVDA_raw_data.csv                # Raw Yahoo Finance data
├── NVDA_processed_data.csv          # Processed features and target labels
│
├── download_data.py                 # Download historical stock data
├── shape.py                         # Dataset exploration
├── create_duplicate_data.py         # Create a working copy of the dataset
├── clean_data.py                    # Data cleaning and preprocessing
├── feature_engineering.py           # Calculate the four input features
├── label_target.py                  # Generate binary target labels
├── save_data.py                     # Save processed dataset
├── split_data.py                    # Chronological training/testing split
│
├── baseline_model.py                # Majority-class baseline
├── logistic_regression.py           # Logistic Regression model
├── random_forest.py                 # Random Forest model
├── compare_models.py                # Compare model performance
├── visualize_results.py             # Generate accuracy comparison chart
├── confusion_matrices.py            # Generate confusion matrices
├── classification_reports.py        # Precision, recall, and F1-score
├── cross_validation.py              # Five-fold time-series cross-validation
├── visualize_cross_validation.py    # Visualize cross-validation performance
│
├── results/
│   ├── README.md
│   ├── model_comparison.png
│   ├── majority-class_baseline_confusion_matrix.png
│   ├── logistic_regression_confusion_matrix.png
│   ├── random_forest_confusion_matrix.png
│   └── cross_validation.png
│
├── screenshots/
│   ├── README.md
│   ├── 01_notebook.png
│   ├── 02_dependencies.png
│   ├── 03_execution.png
│   └── 04_results.png
│
├── requirements.txt                 # Required Python libraries
└── README.md                        # Project documentation
```

The complete Jupyter notebook contains the end-to-end experimental pipeline, from data collection and preprocessing to model training, evaluation, and visualization.

Individual Python scripts are provided as modular references for each stage of the experiment. The `results/` directory contains the generated performance visualizations.


## Technical Specifications

### Development and Execution Environment

| Component | Specification |
|---|---|
| Programming Language | Python 3.13.18 |
| Operating System | Linux 6.6.159+ (x86_64) |
| System Library | glibc 2.39 |
| Development Environment | Google Colaboratory |
| Notebook Format | Jupyter Notebook (.ipynb) |
| Version Control | GitHub |
| Dataset Format | CSV |
| Visualization Format | PNG |
| Hardware Requirements | Standard CPU runtime |
| GPU Required | No |
| Internet Connection | Required for downloading data and dependencies |
| Compilation Required | No |

The complete experimental pipeline was developed and executed in Google Colaboratory. No specialized hardware or GPU acceleration is required to reproduce the experiments.

Python is an interpreted programming language; therefore, no separate compilation step is required.

### Software Dependencies

The following software versions were recorded directly from the Google Colab execution environment.

| Library | Version | Purpose |
|---|---|---|
| yfinance | 0.2.66 | Historical stock market data retrieval |
| pandas | 2.2.3 | Data preprocessing and feature engineering |
| NumPy | 2.4.6 | Numerical computation |
| scikit-learn | 1.6.1 | Model training, evaluation, and cross-validation |
| Matplotlib | 3.10.0 | Experimental result visualization |

The recorded dependency versions are listed in `requirements.txt` to support reproducibility.

![Software Environment and Library Versions](screenshots/02_dependencies.png)

*Software environment and dependency versions obtained directly from Google Colab.*

### Experimental Configuration

| Parameter | Configuration |
|---|---|
| Stock Ticker | NVDA |
| Data Period | January 2020 – December 2025 |
| Training Samples | 1,200 |
| Testing Samples | 301 |
| Training/Testing Split | Approximately 80:20, chronological |
| Boundary Gap | 1 observation |
| Random State | 42 |
| Cross-Validation | Five-fold TimeSeriesSplit |
| Cross-Validation Gap | 1 observation |
| Logistic Regression Maximum Iterations | 1,000 |
| Random Forest Number of Trees | 100 |
| Random Forest Maximum Depth | 5 |



## How to Run and Reproduce the Experiments

The complete experiment can be reproduced using the provided Jupyter notebook. The recommended execution environment is Google Colaboratory, which does not require a local Python installation.

### Step 1: Access the GitHub Repository

Navigate to the project repository:

https://github.com/roshia3/nvda-ml-forecasting

The repository contains the complete source code, datasets, notebook, and experimental visualizations.

### Step 2: Open the Notebook in Google Colab

1. Navigate to https://colab.research.google.com/.
2. Select **File > Open notebook**.
3. Select the **GitHub** tab.
4. Enter the following repository URL:

   https://github.com/roshia3/nvda-ml-forecasting

5. Select `NVDA_Stock_Prediction.ipynb`.

Alternatively, download the `.ipynb` file from the repository and upload it directly to Google Colab.

![Opening the Notebook](screenshots/01_notebook.png)


### Step 3: Configure the Runtime and Dependencies

Connect to the Google Colab runtime. A standard CPU runtime is sufficient for this experiment.

The original execution environment used Python 3.13.18. The recorded library versions are provided in `requirements.txt`.

To install the recorded dependencies, upload `requirements.txt` to the Colab session and execute the following command in a notebook cell:

```python
!pip install -r requirements.txt
```

Restart the runtime if prompted before executing the remaining notebook cells.

The software environment and installed library versions can be verified using the following code:

```python
import sys
import platform
from importlib.metadata import version

print("Python:", sys.version.split()[0])
print("Operating System:", platform.platform())

for library in [
    "yfinance",
    "pandas",
    "numpy",
    "scikit-learn",
    "matplotlib"
]:
    print(f"{library}: {version(library)}")
```

![Software Environment](screenshots/02_dependencies.png)

### Step 4: Load the Dataset

The notebook retrieves historical NVIDIA stock market data from Yahoo Finance using the `yfinance` library.

The dataset covers daily trading observations from January 2020 through December 2025.

The original dataset is also included in the repository as:

- `NVDA_raw_data.csv`

The processed dataset is available as:

- `NVDA_processed_data.csv`

Both datasets are included directly in the repository, so no separate external data storage service is required.

### Step 5: Execute the Experimental Pipeline

From the Google Colab menu, select:

**Runtime > Run all**

The notebook executes the following stages sequentially:

1. Historical data retrieval
2. Dataset exploration
3. Data cleaning and preprocessing
4. Feature engineering
5. Binary target generation
6. Chronological training and testing split
7. Majority-class baseline evaluation
8. Logistic Regression training and evaluation
9. Random Forest training and evaluation
10. Classification metrics and confusion matrices
11. Five-fold time-series cross-validation
12. Experimental result visualization

All cells should be executed in their original order because later cells depend on variables created in earlier cells.

![Notebook Execution](screenshots/03_execution.png)

### Step 6: Verify the Dataset Partitions

After preprocessing and chronological partitioning, the expected sample sizes are:

| Dataset Partition | Expected Observations |
|---|---:|
| Total Processed Dataset | 1,502 |
| Training Dataset | 1,200 |
| Testing Dataset | 301 |
| Excluded Boundary Observation | 1 |

![Dataset Partitions](results/05_dataset_split.png)

### Step 7: Verify Model Performance

After model training and evaluation, the expected accuracy values from the original experiment are:

| Model | Training Accuracy | Testing Accuracy |
|---|---:|---:|
| Majority-Class Baseline | 54.67% | 52.82% |
| Logistic Regression | 54.50% | 54.15% |
| Random Forest | 69.92% | 52.16% |

![Model Evaluation Output](screenshots/04_results.png)

The notebook also generates a grouped bar chart comparing training and testing accuracy.

![Training and Testing Accuracy](results/training_testing_accuracy.png)

### Step 8: Verify Cross-Validation Results

The five-fold time-series cross-validation procedure should produce the following mean accuracy values for the original dataset and experimental configuration:

| Model | Mean Accuracy | Standard Deviation |
|---|---:|---:|
| Majority-Class Baseline | 54.00% | 2.68 pp |
| Logistic Regression | 53.70% | 2.23 pp |
| Random Forest | 53.80% | 2.18 pp |

*pp = percentage points.*

![Cross-Validation Output](screenshots/08_cross_validation.png)

### Step 9: Access Generated Results

The notebook generates experimental visualizations, including:

- `model_comparison.png`
- `training_testing_accuracy.png`
- `majority-class_baseline_confusion_matrix.png`
- `logistic_regression_confusion_matrix.png`
- `random_forest_confusion_matrix.png`
- `cross_validation.png`

Copies of the original experimental visualizations are available in the `results/` directory.

### Reproducibility Notes

- The complete Jupyter notebook is the primary executable source file.
- Individual Python scripts are provided as modular references for different stages of the experimental pipeline. They share variables and are not intended to be executed independently.
- A fixed random state of 42 was used for Logistic Regression and Random Forest.
- Chronological data partitioning and training-only feature standardization were used to prevent information leakage.
- The original and processed datasets are preserved in the repository.
- Historical data retrieved from Yahoo Finance may be revised by the data provider. Software version differences may also affect reproduced results.
- For reproduction of the original experiment, the archived datasets and original software versions should be used.


---


## References

1. Ran Aroussi. 2026. *ranaroussi/yfinance*. Retrieved December 8, 2026 from [https://github.com/ranaroussi/yfinance](https://github.com/ranaroussi/yfinance).

2. Michel Ballings, Dirk Van Den Poel, Nathalie Hespeels, and Ruben Gryp. 2015. Evaluating multiple classifiers for stock price direction prediction. *Expert Systems with Applications* 42, 20 (November 2015), 7046–7056. [https://doi.org/10.1016/j.eswa.2015.05.013](https://doi.org/10.1016/j.eswa.2015.05.013).

3. Leo Breiman. 2001. Random Forests. *Machine Learning* 45, 1 (October 2001), 5–32. [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).

4. Eugene F. Fama. 1970. Efficient Capital Markets: A Review of Theory and Empirical Work. *The Journal of Finance* 25, 2 (May 1970), 383–417. [https://doi.org/10.2307/2325486](https://doi.org/10.2307/2325486).

5. Thomas Fischer and Christopher Krauss. 2018. Deep learning with long short-term memory networks for financial market predictions. *European Journal of Operational Research* 270, 2 (October 2018), 654–669. [https://doi.org/10.1016/j.ejor.2017.11.054](https://doi.org/10.1016/j.ejor.2017.11.054).

6. Charles R. Harris, K. Jarrod Millman, Stéfan J. Van Der Walt, Ralf Gommers, Pauli Virtanen, David Cournapeau, Eric Wieser, Julian Taylor, Sebastian Berg, Nathaniel J. Smith, Robert Kern, Matti Picus, Stephan Hoyer, Marten H. Van Kerkwijk, Matthew Brett, Allan Haldane, Jaime Fernández Del Río, Mark Wiebe, Pearu Peterson, Pierre Gérard-Marchant, Kevin Sheppard, Tyler Reddy, Warren Weckesser, Hameer Abbasi, Christoph Gohlke, and Travis E. Oliphant. 2020. Array programming with NumPy. *Nature* 585, 7825 (September 2020), 357–362. [https://doi.org/10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).

7. John D. Hunter. 2007. Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering* 9, 3 (2007), 90–95. [https://doi.org/10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55).

8. Christopher Krauss, Xuan Anh Do, and Nicolas Huck. 2017. Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500. *European Journal of Operational Research* 259, 2 (June 2017), 689–702. [https://doi.org/10.1016/j.ejor.2016.10.031](https://doi.org/10.1016/j.ejor.2016.10.031).

9. Wes McKinney. 2010. Data Structures for Statistical Computing in Python. In *Proceedings of the 9th Python in Science Conference*, Austin, Texas, 56–61. [https://doi.org/10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a).

10. Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, and Édouard Duchesnay. 2011. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research* 12, 85 (2011), 2825–2830. Retrieved December 8, 2026 from [http://jmlr.org/papers/v12/pedregosa11a.html](http://jmlr.org/papers/v12/pedregosa11a.html).

11. NVIDIA Corporation (NVDA) Stock Historical Prices & Data. *Yahoo Finance*. Retrieved December 8, 2026 from [https://finance.yahoo.com/quote/NVDA/history/](https://finance.yahoo.com/quote/NVDA/history/).

---

*Educational research project. Not financial advice.*
