# Missing Category Imputation: Handling Missing Categorical Data

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-orange)](https://scikit-learn.org/)
[![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-green)](https://scikit-learn.org/stable/)
[![Data Preprocessing](https://img.shields.io/badge/Focus-Data%20Preprocessing-purple)](https://scikit-learn.org/stable/modules/impute.html)

---

## Project Overview

Missing values are a common problem in real-world datasets, particularly in categorical features such as location, property type, neighborhood, or customer segment.

A common approach is to replace missing categorical values with the most frequent category (mode imputation). However, this can hide the fact that a value was originally missing.

**Missing Category Imputation** addresses this by replacing missing observations with a new category, such as `"Missing"`, `"Unknown"`, or `"Not Available"`.

This project demonstrates how to apply this technique to a **Housing Dataset (`housing_dataset.csv`)** using Pandas and Scikit-learn's `SimpleImputer`.

The objective is to understand how missingness can be represented explicitly during data preprocessing instead of replacing missing values with an existing category.

---

## What Is Missing Category Imputation?

Missing Category Imputation is a technique for handling missing values in categorical features by assigning them a dedicated category.

For example, consider a categorical feature named `Neighborhood`:

**Before imputation**

| Neighborhood |
|---|
| Urban |
| Rural |
| NaN |
| Urban |
| NaN |

**After imputation**

| Neighborhood |
|---|
| Urban |
| Rural |
| Missing |
| Urban |
| Missing |

The missing observations are now represented by a separate category.

Instead of assuming what the original values might have been, we preserve the information that those values were unavailable.

---

## Why Use This Technique?

Replacing missing values with a new category can be useful when the absence of information may itself contain a meaningful signal.

For example:
- A property without a recorded neighborhood may have a different data collection history.
- A missing customer category may indicate incomplete registration information.
- An unavailable product attribute may be associated with a particular business process.

Potential benefits include:

- **Preserving missingness information:** The model can distinguish missing observations from existing categories.
- **Avoiding arbitrary category replacement:** Missing values are not assigned to an unrelated existing category.
- **Categorical compatibility:** The technique works naturally with categorical features.
- **Pipeline integration:** Scikit-learn supports constant imputation within preprocessing pipelines.
- **Potential predictive value:** Some models may learn patterns associated with the newly created category.

**Important:** A dedicated missing category does not guarantee better model performance or eliminate statistical bias. Its usefulness should be evaluated using an appropriate validation strategy.

---

## Dataset Description

This project uses a Housing Dataset stored as:

```text
housing_dataset.csv
```

The dataset is used to demonstrate missing-value detection and categorical feature imputation.

The workflow focuses on:
- Loading and exploring the dataset.
- Identifying missing values.
- Examining categorical columns.
- Replacing missing values with a dedicated category.
- Comparing category frequencies before and after imputation.

The exact column names and dataset statistics should be taken from the supplied dataset rather than assumed.

---

## Missing Category Imputation Workflow

The project follows this general preprocessing workflow:

```text
             Raw Housing Dataset
                      |
                      v
              Data Exploration
                      |
                      v
           Missing Value Detection
                      |
                      v
         Identify Categorical Features
                      |
                      v
             Missing Value Profiling
                      |
                      v
          Create a Dedicated Category
                      |
              +-------+-------+
              |               |
              v               v
        Pandas Method    Scikit-learn Method
         fillna()         SimpleImputer
              |               |
              +-------+-------+
                      |
                      v
          Compare Category Frequencies
                      |
                      v
          Complete Categorical Features
```

---

## Implementation

### 1. Import Required Libraries

```python
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer

import matplotlib.pyplot as plt
import seaborn as sns
```

### 2. Load the Dataset

```python
df = pd.read_csv("housing_dataset.csv")

print(df.head())
print(df.info())
```

This step helps understand the dataset structure, feature types, and available observations.

### 3. Identify Missing Values

```python
print(df.isnull().sum())
```

To calculate the percentage of missing values in each column:

```python
missing_percentage = (df.isnull().mean() * 100).sort_values(
    ascending=False
)

print(missing_percentage)
```

This helps identify which features require missing-value treatment.

### 4. Identify Categorical Features

```python
categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

print(categorical_columns)
```

Categorical features should be examined before applying imputation to ensure that the selected replacement category is appropriate.

### 5. Manual Imputation Using Pandas

Pandas provides a simple way to replace missing values with a custom category.

```python
df["column"] = df["column"].fillna("Missing")
```

Replace `"column"` with the actual categorical feature name.

This creates a new category for observations that previously contained missing values.

### 6. Imputation Using Scikit-learn

Scikit-learn provides `SimpleImputer` with a constant strategy.

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(
    strategy="constant",
    fill_value="Missing"
)
```

Apply it to the selected categorical feature:

```python
df[["column"]] = imputer.fit_transform(df[["column"]])
```

For multiple categorical features:

```python
categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

imputer = SimpleImputer(
    strategy="constant",
    fill_value="Missing"
)

df[categorical_columns] = imputer.fit_transform(
    df[categorical_columns]
)
```

**Note:** These examples illustrate the technique. Replace placeholder column names with the actual columns in your dataset. In a predictive ML workflow, fit the imputer on training data and use the fitted imputer to transform validation and test data.

---

## Category Frequency Analysis

An important part of missing category imputation is understanding how the new category affects the distribution of categorical features.

### Before Imputation

```python
df["column"].value_counts(dropna=False)
```

This displays the frequency of existing categories and missing observations.

### After Imputation

```python
df["column"].value_counts(dropna=False)
```

After imputation, the missing observations should appear under the newly created `"Missing"` category.

### Visualizing Category Frequencies

```python
df["column"].value_counts(dropna=False).plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Category Frequency Distribution")
plt.xlabel("Categories")
plt.ylabel("Frequency")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

Frequency analysis helps verify whether missing observations have been represented correctly.

---

## Comparison of Missing Value Imputation Strategies

| Strategy | Data Type | Main Idea | Important Consideration |
|---|---|---|---|
| Mean Imputation | Numerical | Replace with mean | Can be affected by outliers |
| Median Imputation | Numerical | Replace with median | Can reduce variability |
| Frequent Value Imputation | Categorical | Replace with mode | Can increase the dominant category's frequency |
| Missing Category Imputation | Categorical | Create a new category | May increase feature cardinality |

The choice of strategy should depend on the dataset, the missingness mechanism, and the intended machine learning task.

---

## Important Statistical Considerations

### 1. Missingness Mechanisms

Missing values can occur for different reasons:

- **MCAR (Missing Completely at Random):** Missingness is unrelated to observed or unobserved data.
- **MAR (Missing at Random):** Missingness depends on other observed variables.
- **MNAR (Missing Not at Random):** Missingness depends on the missing value itself or other unobserved information.

A dedicated missing category can be useful under different missingness mechanisms, but it does not identify the mechanism or automatically correct missing-data bias.

### 2. Missingness as Information

Sometimes, the absence of a value contains useful information.

A separate category allows a machine learning model to learn whether missing observations are associated with a particular target pattern.

However, this relationship should be validated rather than assumed.

### 3. Avoiding Data Leakage

For predictive modelling, the imputer should be fitted only on the training data.

The same fitted transformation should then be applied to validation and test data.

This ensures that preprocessing does not use information from held-out observations.

---

## Engineering Limitations

### Increased Cardinality

Creating a new category increases the number of unique categories in a feature.

This can increase the dimensionality of the data after One-Hot Encoding.

### Sparse Categories

If only a few observations contain missing values, the new category may have very low frequency.

Models may not learn a reliable pattern from such a small group.

### Potential Noise

If missingness is unrelated to the target, the new category may not provide useful predictive information.

### Category Name Conflicts

The replacement value, such as `"Missing"`, should not already represent a genuine category in the original dataset. Otherwise, actual and imputed observations may become indistinguishable.

### Encoding Considerations

Categorical features generally need to be encoded before being used by many machine learning algorithms.

For example, One-Hot Encoding can represent the new missing category as a separate binary feature.

---

## Integrating Imputation with a Machine Learning Pipeline

Missing category imputation can be combined with One-Hot Encoding using Scikit-learn.

The following is an illustrative example for a categorical feature:

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Missing"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])
```

This pipeline:
1. Replaces missing categorical values with `"Missing"`.
2. Converts categorical values into numerical representations.
3. Handles categories not observed during training through `handle_unknown="ignore"`.

It can be incorporated into a `ColumnTransformer` alongside numerical preprocessing when building a complete machine learning workflow.

---

## Tech Stack and Dependencies

| Category | Technologies |
|---|---|
| Programming Language | Python 3.9+ |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Development Environment | Jupyter Notebook / Python |

### Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## Repository Structure

The following is an illustrative repository structure. Adjust the filenames to match the files committed to GitHub.

```text
Missing-category-imputation/
│
├── Missing-category-imputation.py
├── housing_dataset.csv
├── README.md
└── requirements.txt
```

---

## Key Learning Outcomes

After completing this project, you should understand:

- What missing category imputation is.
- Why missing values in categorical features need special treatment.
- How to replace missing values with a dedicated category using Pandas.
- How to implement constant imputation with Scikit-learn.
- How to analyze missing-value percentages and category frequencies.
- How missingness can potentially provide predictive information.
- The limitations of adding a new category.
- How to integrate imputation with One-Hot Encoding and ML pipelines.
- Why fitting preprocessing transformations on training data is important.

---

## Conclusion

Missing Category Imputation is a useful preprocessing technique for handling missing categorical data.

Instead of replacing missing observations with an existing category, it creates a separate category such as `"Missing"` or `"Unknown"`. This preserves the information that a value was unavailable and allows machine learning models to potentially learn patterns associated with missingness.

Through the Housing Dataset, this project demonstrates manual imputation with Pandas and constant imputation with Scikit-learn's `SimpleImputer`.

The technique is simple to implement, but its effectiveness depends on the dataset and should be evaluated through proper validation.

---

## Future Improvements

- Compare Missing Category Imputation with Frequent Value Imputation.
- Evaluate the effect of different replacement categories.
- Compare model performance before and after imputation.
- Integrate imputation with One-Hot Encoding.
- Build complete preprocessing pipelines using `ColumnTransformer`.
- Study the effect of missingness mechanisms on imputation decisions.
- Explore advanced categorical encoding techniques.

---

**If you find this project useful, consider giving the repository a star!**
