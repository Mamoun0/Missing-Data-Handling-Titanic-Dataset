# Missing Data Handling & Imputation Techniques

## Overview

This project explores different strategies for handling missing data using the Titanic dataset. The objective is to analyse missing values, compare imputation techniques, and evaluate their impact on a machine learning classification task.

Rather than applying a single imputation method, several approaches are compared to understand how the choice of imputation strategy can influence data quality and predictive performance.

## Objectives

- Identify and analyse missing values in a dataset.
- Apply different numerical and categorical imputation techniques.
- Compare imputation strategies using Mean Absolute Error (MAE).
- Evaluate the impact of imputation on a Logistic Regression model.

## Dataset

**Titanic Dataset**

The dataset contains 891 passenger records and 12 original features, including:

- Passenger class (`Pclass`)
- Age (`Age`)
- Gender (`Gender`)
- Fare (`Fare`)
- Number of siblings and spouses (`SibSp`)
- Number of parents and children (`Parch`)
- Survival status (`Survived`)

The main missing-value issues concern:

- `Age`: 177 missing values.
- `Cabin`: 687 missing values.
- `Embarked`: 2 missing values.

## Methodology

### 1. Missing Data Analysis

- Inspected dataset structure and missing-value distribution.
- Calculated missing-value counts and percentages.
- Visualised missing values using a heatmap.

### 2. Imputation Techniques

Different strategies were applied and compared:

- Mean Imputation
- Median Imputation
- Group-Based Median Imputation (Gender and Passenger Class)
- Mode Imputation for categorical data
- Cabin feature transformation using a binary `HasCabin` variable

### 3. Imputation Evaluation

To evaluate numerical imputation methods, 10% of the originally observed Age values were randomly masked.

The imputed values were then compared with their original values using Mean Absolute Error (MAE).

**Results:**

| Imputation Method | MAE |
|---|---:|
| Mean | 11.7781 |
| Median | 11.7676 |
| Group-Based Median | **10.7394** |

Group-based median imputation achieved the lowest MAE in this experiment.

### 4. Machine Learning Evaluation

Two Logistic Regression pipelines were developed to compare:

- Median Imputation
- K-Nearest Neighbors (KNN) Imputation

The models were evaluated using Accuracy and F1-score.

| Model | Accuracy | F1-score |
|---|---:|---:|
| Median Imputation | **0.8101** | **0.7385** |
| KNN Imputation | **0.8101** | 0.7302 |

Median imputation achieved a slightly higher F1-score, while both approaches produced the same accuracy.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Repository Structure

```text
Missing-Data-Handling-Titanic-Dataset/
│
├── titanic_missing_values.ipynb
├── titanic_train.csv
└── README.md
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/Mamoun0/Missing-Data-Handling-Titanic-Dataset
```

2. Navigate to the project directory:

```bash
cd Missing-Data-Handling-Titanic-Dataset
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

4. Launch Jupyter Notebook:

```bash
jupyter notebook
```

5. Open `titanic_missing_values.ipynb` and execute the cells sequentially.

## Key Takeaways

This project demonstrates the importance of selecting appropriate missing-data strategies rather than relying on a single default method.

The results show that group-based median imputation can reduce imputation error when relevant grouping variables are available. The model comparison also highlights how preprocessing choices can influence downstream classification performance.
