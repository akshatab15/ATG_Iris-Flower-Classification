
# ==========================================
# IRIS FLOWER CLASSIFICATION
# AI Tech Gen Technologies Internship
# ==========================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Create output folder
os.makedirs("outputs", exist_ok=True)

# 2. Load Iris Dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

species_names = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
}

df["species_name"] = df["species"].map(species_names)

print("\n========== DATASET OVERVIEW ==========")
print(df.head())
print("\nDataset Shape:", df.shape)

# 3. Data Understanding
print("\n========== DATA INFORMATION ==========")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# 4. Data Cleaning
df = df.drop_duplicates().copy()

print("\n========== AFTER DATA CLEANING ==========")
print("Cleaned Dataset Shape:", df.shape)
print("Remaining Duplicates:", df.duplicated().sum())

print("\nSpecies Distribution:")
print(df["species_name"].value_counts())

# 5. Species Count Plot
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="species_name")
plt.title("Count of Each Iris Species")
plt.xlabel("Flower Species")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/species_count.png")
plt.close()

# 6. Pair Plot
pair_plot = sns.pairplot(
    df,
    vars=iris.feature_names,
    hue="species_name",
    diag_kind="hist"
)
pair_plot.savefig("outputs/pairplot.png")
plt.close("all")

# 7. Correlation Heatmap
plt.figure(figsize=(8, 6))
correlation = df[iris.feature_names].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("\nVisualization graphs saved in outputs folder.")

# 8. Feature Selection
X = df[iris.feature_names]
y = df["species"]

# 9. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 10. Model Building
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

# 11. Model Training
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# 12. Prediction
y_pred = model.predict(X_test)

# 13. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

# 14. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# 15. Save Trained Model
joblib.dump(model, "iris_model.pkl")

# 16. Test a New Flower Prediction
sample = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=iris.feature_names
)

prediction = model.predict(sample)

print("\n========== NEW FLOWER PREDICTION ==========")
print("Predicted Flower:", iris.target_names[prediction[0]])

print("\n========== PROJECT COMPLETED ==========")
