import pandas as pd
import os

# Create data folder if it does not already exist
os.makedirs("data", exist_ok=True)


# ==============================
# Diabetes Dataset
# ==============================

diabetes_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

diabetes_columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

diabetes_df = pd.read_csv(diabetes_url, names=diabetes_columns)

diabetes_df.to_csv("data/diabetes.csv", index=False)

print("Diabetes dataset downloaded successfully!")
print("File saved as: data/diabetes.csv")
print("Diabetes dataset shape:", diabetes_df.shape)


# ==============================
# Heart Disease Dataset
# ==============================

heart_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

heart_columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]

heart_df = pd.read_csv(
    heart_url,
    names=heart_columns,
    na_values="?"
)

# Remove rows with missing values
heart_df = heart_df.dropna()

# Convert target into binary form
# 0 means no heart disease
# 1, 2, 3, 4 mean heart disease
heart_df["target"] = heart_df["target"].apply(lambda x: 1 if x > 0 else 0)

heart_df.to_csv("data/heart.csv", index=False)

print("\nHeart disease dataset downloaded successfully!")
print("File saved as: data/heart.csv")
print("Heart disease dataset shape:", heart_df.shape)

print("\nFirst 5 rows of heart disease dataset:")
print(heart_df.head())