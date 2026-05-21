import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Create output folder if it does not exist
os.makedirs("eda_outputs", exist_ok=True)


# ==============================
# Diabetes EDA Graphs
# ==============================

diabetes_df = pd.read_csv("data/diabetes.csv")

print("Diabetes dataset loaded successfully!")

# Diabetes class distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="Outcome", data=diabetes_df)
plt.title("Diabetes Class Distribution")
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.xticks([0, 1], ["No Diabetes", "Diabetes"])
plt.tight_layout()
plt.savefig("eda_outputs/diabetes_class_distribution.png")
plt.close()

print("Saved: eda_outputs/diabetes_class_distribution.png")


# Diabetes correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(diabetes_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Diabetes Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_outputs/diabetes_correlation_heatmap.png")
plt.close()

print("Saved: eda_outputs/diabetes_correlation_heatmap.png")


# ==============================
# Heart Disease EDA Graphs
# ==============================

heart_df = pd.read_csv("data/heart.csv")

print("\nHeart disease dataset loaded successfully!")

# Heart disease class distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="target", data=heart_df)
plt.title("Heart Disease Class Distribution")
plt.xlabel("Target")
plt.ylabel("Count")
plt.xticks([0, 1], ["No Heart Disease", "Heart Disease"])
plt.tight_layout()
plt.savefig("eda_outputs/heart_class_distribution.png")
plt.close()

print("Saved: eda_outputs/heart_class_distribution.png")


# Heart disease correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(heart_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Heart Disease Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_outputs/heart_correlation_heatmap.png")
plt.close()

print("Saved: eda_outputs/heart_correlation_heatmap.png")


print("\nAll EDA graphs generated successfully!")