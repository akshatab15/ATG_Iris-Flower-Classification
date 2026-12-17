# Iris Flower Classification Project

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

# Load Iris Dataset
iris = load_iris()

# Convert dataset into DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add target column
df['species'] = iris.target

# Display first five rows
print("First Five Rows:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)


# Dataset Description
print("\nStatistical Summary:")
print(df.describe())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Check Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Species Distribution
print("\nSpecies Distribution:")
print(df['species'].value_counts())



# Remove Duplicate Records
df = df.drop_duplicates()

print("\nDataset Shape After Removing Duplicates:")
print(df.shape)

print("\nDuplicate Records After Cleaning:")
print(df.duplicated().sum())

# Convert species numbers into flower names

species_names = {
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
}

df['species_name'] = df['species'].map(species_names)

print("\nSpecies Names:")
print(df[['species', 'species_name']].head())

# Species Count Visualization

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x='species_name'
)

plt.title("Count of Each Iris Species")
plt.xlabel("Flower Species")
plt.ylabel("Count")

plt.savefig("species_count.png")
plt.show()

# Pair Plot

sns.pairplot(
    df,
    hue='species_name',
    diag_kind='hist'
)

plt.savefig("pairplot.png")
plt.show()

# Correlation Heatmap

plt.figure(figsize=(8, 6))

correlation = df[
    iris.feature_names
].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Feature Correlation Heatmap")

plt.savefig("correlation_heatmap.png")
plt.show()