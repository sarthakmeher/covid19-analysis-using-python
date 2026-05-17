# =====================================================
# COVID-19 Global Data Analysis Project
# Final Debugged Version
# =====================================================

# ======================
# Import Libraries
# ======================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Chart Style
plt.style.use("ggplot")

# ======================
# Load Dataset
# ======================

df = pd.read_csv("covid_19.csv")

print("Dataset Loaded Successfully!\n")

# ======================
# Dataset Information
# ======================

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# ======================
# Missing Values
# ======================

print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing values
df.fillna(0, inplace=True)

# ======================
# Feature Engineering
# ======================

# Convert values into thousands
df["Confirmed_k"] = df["Confirmed"] / 1000
df["Deaths_k"] = df["Deaths"] / 1000
df["Recovered_k"] = df["Recovered"] / 1000
df["Active_k"] = df["Active"] / 1000

# ======================
# Summary Statistics
# ======================

print("\nSummary Statistics:")
print(df.describe())

# =====================================================
# Visualization 1
# Top 5 Countries by Confirmed Cases
# =====================================================

country_trend = (
    df.groupby("Country")["Confirmed"]
    .max()
    .sort_values(ascending=False)
    .head(5)
)

print("\nTop 5 Countries:")
print(country_trend)

plt.figure(figsize=(10, 5))

plt.plot(
    list(country_trend.index),
    list(country_trend.values),
    marker='o',
    linewidth=3
)
plt.title("Top 5 Countries by Confirmed COVID-19 Cases")

plt.xlabel("Country")
plt.ylabel("Confirmed Cases")

plt.xticks(rotation=45)

plt.grid(True)

plt.tight_layout()

plt.show()

# =====================================================
# Visualization 2
# Pie Chart
# =====================================================

plt.figure(figsize=(7, 7))

plt.pie(
    list(country_trend.values),
    labels=list(country_trend.index),
    autopct='%1.1f%%',
    startangle=140
)

plt.title("Share of Confirmed Cases")

plt.tight_layout()

plt.show()

# =====================================================
# Visualization 3
# Active Cases Area Chart
# =====================================================

active_cases = (
    df.groupby("Country")["Active"]
    .max()
    .sort_values(ascending=False)
    .head(5)
)

x = np.arange(len(active_cases))

plt.figure(figsize=(10, 5))
plt.figure(figsize=(10, 5))

plt.fill_between(
    x,
    list(active_cases.values),
    alpha=0.7
)

plt.xticks(
    x,
    list(active_cases.index),
    rotation=45
)

plt.title("Top 5 Countries by Active Cases")

plt.xlabel("Country")
plt.ylabel("Active Cases")

plt.tight_layout()

plt.show()

# =====================================================
# Visualization 4
# Confirmed vs Recovered
# =====================================================

top5 = (
    df.groupby("Country")[["Confirmed", "Recovered"]]
    .max()
    .sort_values("Confirmed", ascending=False)
    .head(5)
)

x = np.arange(len(top5))
width = 0.35

plt.figure(figsize=(10, 5))

plt.bar(
    x,
    top5["Confirmed"],
    width,
    label="Confirmed"
)

plt.bar(
    x + width,
    list(top5["Recovered"]),
    width,
    label="Recovered"
)

plt.xlabel("Country")
plt.ylabel("Cases")

plt.title("Confirmed vs Recovered Cases")

plt.xticks(
    x + width / 2,
    list(top5.index),
    rotation=45
)

plt.legend()

plt.grid(axis='y')

plt.tight_layout()

plt.show()
# =====================================================
# Visualization 5
# Scatter Plot
# =====================================================

plt.figure(figsize=(8, 5))

plt.scatter(
    df["Confirmed"],
    df["Deaths"],
    alpha=0.5
)

plt.title("Confirmed Cases vs Death Cases")

plt.xlabel("Confirmed Cases")
plt.ylabel("Deaths")

plt.grid(True)

plt.tight_layout()

plt.show()

# =====================================================
# Visualization 6
# Correlation Heatmap
# =====================================================

plt.figure(figsize=(8, 5))

correlation = df[
    ["Confirmed", "Deaths", "Recovered", "Active"]
].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm"
)

plt.title("COVID-19 Correlation Heatmap")

plt.tight_layout()

plt.show()

# =====================================================
# Top 10 Countries
# =====================================================

top10 = (
    df.groupby("Country")[
        ["Confirmed", "Deaths", "Recovered", "Active"]
    ]
    .max()
    .sort_values("Confirmed", ascending=False)
    .head(10)
)

print("\nTop 10 Countries:")
print(top10)

# =====================================================
# Save Cleaned Dataset
# =====================================================

df.to_csv("cleaned_covid19_data.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")

# =====================================================
# End of Project
# =====================================================

print("\nCOVID-19 Global Analysis Completed Successfully!")