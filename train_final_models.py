import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score, roc_auc_score

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline


def train_model(dataset_path, target_column, disease_name, model_save_path):
    print("\n====================================")
    print(f"Training model for: {disease_name}")
    print("====================================")

    # Load dataset
    df = pd.read_csv(dataset_path)

    print("\nDataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Diabetes dataset cleaning
    if disease_name == "Diabetes":
        invalid_zero_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        print("\nInvalid zero values before cleaning:")
        print((df[invalid_zero_columns] == 0).sum())

        for column in invalid_zero_columns:
            df[column] = df[column].replace(0, np.nan)

        print("\nInvalid zero values converted to missing values.")

    # Separate input and output
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    print("\nInput columns:")
    print(X.columns.tolist())

    print("\nTarget column:")
    print(target_column)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    # Models
    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("smote", SMOTE(random_state=42)),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                random_state=42
            ))
        ]),

        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("model", SVC(kernel="rbf", probability=True, random_state=42))
        ])
    }

    best_model = None
    best_model_name = ""
    best_accuracy = 0

    # Train and evaluate all models
    for model_name, model in models.items():
        print("\n------------------------------------")
        print(f"Training: {model_name}")
        print("------------------------------------")

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        print("Accuracy:", round(accuracy * 100, 2), "%")
        print("F1 Score:", round(f1, 3))
        print("ROC-AUC:", round(roc_auc, 3))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = model_name

    # Save best model
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, model_save_path)

    print("\n====================================")
    print(f"Best model for {disease_name}: {best_model_name}")
    print("Best Accuracy:", round(best_accuracy * 100, 2), "%")
    print("Saved at:", model_save_path)
    print("====================================")


# Main program
if __name__ == "__main__":

    train_model(
        dataset_path="data/diabetes.csv",
        target_column="Outcome",
        disease_name="Diabetes",
        model_save_path="models/final_diabetes_model.pkl"
    )

    train_model(
        dataset_path="data/heart.csv",
        target_column="target",
        disease_name="Heart Disease",
        model_save_path="models/final_heart_model.pkl"
    )