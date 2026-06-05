"""
PROJECT 2
Statistical Plots & Distribution Analysis
"""

# =====================================================
# IMPORT LIBRARIES
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy import stats
import warnings

warnings.filterwarnings("ignore")

plt.switch_backend('Agg')

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv("employee data.csv")

# Remove extra spaces
df.columns = df.columns.str.strip()

# Convert Hire Date column
df["Hire Date"] = pd.to_datetime(df["Hire Date"])

# Create Years at Company column
df["Years at Company"] = (
    pd.Timestamp.today() - df["Hire Date"]
).dt.days / 365.25

# =====================================================
# BASIC INFORMATION
# =====================================================

print("=" * 60)
print("EMPLOYEE DATASET INFORMATION")
print("=" * 60)

print("\nFirst 5 Rows:")
print(df.head())

print("\nSummary Statistics:")
print(df[["Salary", "Years at Company"]].describe())

# =====================================================
# HISTOGRAM + KDE : SALARY
# =====================================================

fig, axes = plt.subplots(1, 2, figsize=(14,5))

fig.suptitle("Salary Distribution Analysis")

# Histogram
axes[0].hist(
    df["Salary"],
    bins=15,
    color="skyblue",
    edgecolor="black"
)

axes[0].set_title("Histogram of Salary")

# KDE
x = np.linspace(
    df["Salary"].min(),
    df["Salary"].max(),
    300
)

kde = gaussian_kde(df["Salary"])

axes[1].plot(x, kde(x), color="blue")

axes[1].fill_between(x, kde(x), alpha=0.3)

axes[1].set_title("KDE Plot of Salary")

plt.tight_layout()

plt.savefig("salary_histogram_kde.png")

plt.close()

print("Saved → salary_histogram_kde.png")

# =====================================================
# HISTOGRAM + KDE : YEARS AT COMPANY
# =====================================================

fig, axes = plt.subplots(1, 2, figsize=(14,5))

fig.suptitle("Years at Company Distribution")

# Histogram
axes[0].hist(
    df["Years at Company"],
    bins=15,
    color="orange",
    edgecolor="black"
)

axes[0].set_title("Histogram of Years at Company")

# KDE
x2 = np.linspace(
    df["Years at Company"].min(),
    df["Years at Company"].max(),
    300
)

kde2 = gaussian_kde(df["Years at Company"])

axes[1].plot(x2, kde2(x2), color="darkorange")

axes[1].fill_between(
    x2,
    kde2(x2),
    alpha=0.3,
    color="orange"
)

axes[1].set_title("KDE Plot of Years at Company")

plt.tight_layout()

plt.savefig("tenure_histogram_kde.png")

plt.close()

print("Saved → tenure_histogram_kde.png")

# =====================================================
# SALARY BOXPLOT
# =====================================================

plt.figure(figsize=(8,5))

plt.boxplot(
    df["Salary"],
    patch_artist=True
)

plt.title("Salary Boxplot")

plt.ylabel("Salary")

plt.savefig("salary_boxplot.png")

plt.close()

print("Saved → salary_boxplot.png")

# =====================================================
# SALARY BY LOCATION
# =====================================================

top_locations = (
    df["Location"]
    .value_counts()
    .head(6)
    .index
)

location_data = [
    df[df["Location"] == loc]["Salary"]
    for loc in top_locations
]

plt.figure(figsize=(12,6))

plt.boxplot(
    location_data,
    labels=top_locations,
    patch_artist=True
)

plt.title("Salary Distribution by Location")

plt.xlabel("Location")

plt.ylabel("Salary")

plt.xticks(rotation=20)

plt.savefig("salary_by_location.png")

plt.close()

print("Saved → salary_by_location.png")

# =====================================================
# SALARY BY DEPARTMENT
# =====================================================

top_departments = (
    df["Department"]
    .value_counts()
    .head(8)
    .index
)

department_data = [
    df[df["Department"] == dept]["Salary"]
    for dept in top_departments
]

plt.figure(figsize=(14,6))

plt.boxplot(
    department_data,
    labels=top_departments,
    patch_artist=True
)

plt.title("Salary Distribution by Department")

plt.xlabel("Department")

plt.ylabel("Salary")

plt.xticks(rotation=25)

plt.savefig("salary_by_department.png")

plt.close()

print("Saved → salary_by_department.png")

# =====================================================
# KDE COMPARISON : ACTIVE vs TERMINATED
# =====================================================

plt.figure(figsize=(10,6))

groups = {
    "Active": "blue",
    "Terminated": "red"
}

for status, color in groups.items():

    subset = df[df["Status"] == status]["Salary"]

    if len(subset) > 1:

        kde_group = gaussian_kde(subset)

        x_group = np.linspace(
            subset.min(),
            subset.max(),
            300
        )

        plt.plot(
            x_group,
            kde_group(x_group),
            label=status,
            linewidth=2
        )

plt.title("Salary KDE: Active vs Terminated")

plt.xlabel("Salary")

plt.ylabel("Density")

plt.legend()

plt.savefig("kde_status_comparison.png")

plt.close()

print("Saved → kde_status_comparison.png")

# =====================================================
# OUTLIER DETECTION
# =====================================================

print("\n" + "=" * 60)
print("OUTLIER DETECTION")
print("=" * 60)

Q1 = df["Salary"].quantile(0.25)

Q3 = df["Salary"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR

upper = Q3 + 1.5 * IQR

outliers = df[
    (df["Salary"] < lower) |
    (df["Salary"] > upper)
]

print("\nNumber of Outliers:", len(outliers))

# =====================================================
# SKEWNESS ANALYSIS
# =====================================================

print("\n" + "=" * 60)
print("SKEWNESS ANALYSIS")
print("=" * 60)

salary_skew = stats.skew(df["Salary"])

print("\nSalary Skewness:", salary_skew)

print("Mean Salary:",
      round(df["Salary"].mean(), 2))

print("Median Salary:",
      round(df["Salary"].median(), 2))

print("Standard Deviation:",
      round(df["Salary"].std(), 2))

