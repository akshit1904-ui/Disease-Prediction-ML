# Disease Prediction ML

An end-to-end **supervised learning project** that compares three classification algorithms on two public benchmark datasets and exposes the saved pipelines through a Streamlit interface.

The focus is the machine learning workflow: data preparation, exploratory analysis, class imbalance, model comparison, evaluation and reproducible inference.

> **Educational project only.** This application is not a medical device or diagnostic tool. Its outputs are model scores on historical datasets, not validated clinical risk estimates. Do not use it for healthcare decisions or enter real patient information.

## Project at a glance

| Component | Implementation |
|---|---|
| Tasks | Two independent binary classifiers: diabetes and heart disease |
| Models | Logistic Regression, Random Forest and RBF Support Vector Machine (SVM) |
| Preprocessing | Median imputation; standardization for Logistic Regression and SVM |
| Imbalanced classes | SMOTE applied within each training pipeline |
| Evaluation | Accuracy, F1, ROC-AUC, confusion matrix and classification report |
| Interface | Streamlit form for interactive inference |
| Model persistence | Joblib |

## Data and exploratory analysis

- **Diabetes:** The [Pima Indians Diabetes dataset mirror](https://github.com/jbrownlee/Datasets/blob/master/pima-indians-diabetes.data.csv) contains eight numerical features and the binary `Outcome` label.
- **Heart disease:** The download script uses the [UCI Cleveland dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data), treats `?` as missing, drops incomplete rows and converts the original target values into `0` (absence) or `1` (presence). The resulting dataset contains 13 input features.

The prepared CSV files are included in [`data/`](data/). The download script documents their source URLs and transformations. These are historical benchmark datasets, not clinical validation cohorts.

### Class distributions

| Diabetes | Heart disease |
|---|---|
| ![Diabetes class distribution](eda_outputs/diabetes_class_distribution.png) | ![Heart disease class distribution](eda_outputs/heart_class_distribution.png) |

Explore the corresponding [diabetes correlation heatmap](eda_outputs/diabetes_correlation_heatmap.png) and [heart disease correlation heatmap](eda_outputs/heart_correlation_heatmap.png). Correlations are descriptive, not causal evidence.

## Machine learning workflow

```mermaid
flowchart LR
    A[Benchmark CSV files] --> B[Clean and split data]
    B --> C[Stratified 80% training set]
    B --> D[20% test set]
    C --> E[Imputation and scaling where applicable]
    E --> F[SMOTE]
    F --> G[LR / RF / SVM]
    G --> H[Evaluate candidates]
    D --> H
    H --> I[Select by test accuracy and save pipeline]
    I --> J[Streamlit demo]
```

1. **Clean:** For diabetes data, zero entries in glucose, blood pressure, skin thickness, insulin and BMI are converted to missing values before training.
2. **Split:** Use a stratified 80/20 train-test split with `random_state=42`.
3. **Fit:** Train each candidate with median imputation and SMOTE inside an imbalanced-learn pipeline; scale features for Logistic Regression and SVM. The test partition is not resampled.
4. **Evaluate:** Print accuracy, F1, ROC-AUC, confusion matrix and per-class precision/recall.
5. **Export:** Save the pipeline with the highest test accuracy for each dataset and reuse it in the Streamlit interface.

## Quick start

Requirements: Python 3 and pip. Run the commands from the repository root.

```bash
git clone https://github.com/akshit1904-ui/Disease-Prediction-ML.git
cd Disease-Prediction-ML
python -m venv .venv
```

Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install dependencies, regenerate the analysis, retrain both models and launch the demo:

```bash
python -m pip install -r requirements.txt
python generate_eda_graphs.py
python train_final_models.py
python -m streamlit run app.py
```

The repository includes prepared datasets, so no dataset download is required for the steps above. To recreate the CSV files from their original download URLs, run `python download_data.py` first (requires internet access; overwrites the prepared CSV files). Retraining regenerates the model files under `models/` and helps avoid dependency-version mismatches with the bundled Joblib files.

In Streamlit, choose either prediction type, use the example form values, and click the prediction button to inspect the class output and model score. This is a local demonstration with synthetic input values, not guidance for an individual patient.

## Repository structure

```text
Disease-Prediction-ML/
├── app.py                   # Streamlit inference demo
├── download_data.py         # Dataset acquisition and preparation
├── generate_eda_graphs.py    # Class distributions and correlation heatmaps
├── train_final_models.py    # Model pipelines, evaluation and export
├── requirements.txt
├── data/                    # Prepared CSVs
├── eda_outputs/             # Saved EDA charts
└── models/                  # Serialized pipelines
```

## Evaluation and limitations

Run `python train_final_models.py` to obtain the comparison metrics for both datasets in your environment. No headline accuracy is claimed here without a reproducible evaluation result.

The current implementation is a useful baseline, not an unbiased final benchmark:

- Model selection uses accuracy on the same held-out test set that reports evaluation metrics. A stronger protocol would choose models using stratified cross-validation on training data, then evaluate once on an untouched test set.
- Basic SMOTE can interpolate categorical-coded heart-disease features into invalid intermediate values. A mixed-type strategy such as SMOTENC or class weighting should be evaluated.
- Diabetes training converts certain zeros to missing values, while the inference form permits zeros without explicitly applying that transformation. Consistent input validation and cleaning should be added to the inference path.
- The app's predicted probabilities have not been externally validated or calibrated for clinical use.
- Package versions are not pinned. Record the environment and seed when comparing results; retrain if the bundled models are incompatible with your installed package versions.

## Skills demonstrated

Python · pandas · scikit-learn · imbalanced-learn · feature preprocessing · supervised classification · model evaluation · exploratory data analysis · Matplotlib · Seaborn · Streamlit · Joblib
