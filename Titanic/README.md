# Titanic Survival Prediction (`Titanic`)

A binary classification machine learning notebook on the **Kaggle Titanic** dataset (`891` passengers) covering exploratory data analysis (EDA), feature engineering, scaling, and model comparison.

## Data Cleaning & Feature Engineering

1. **Column Selection & Missing Values**
   - Dropped identifier/high-cardinality/sparse columns: `PassengerId`, `Name`, `Cabin` (`687` missing), `Embarked` (`2` missing), `Ticket`.
   - Imputed `Age` (`177` missing) using the **gender-specific median** (`clean_data.groupby('Sex')['Age'].transform('median')`).
   - Exported cleaned dataset to `titanic_cleaned.csv` (`891` rows, `10` columns).

2. **Engineered Features**
   - `FamilySize`: `SibSp + Parch + 1`
   - `IsAlone`: Binary indicator (`1` if `FamilySize == 1`, else `0`)
   - `AgeGroup`: Binned `Age` into `['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']` using edges `[0, 12, 18, 35, 60, 100]`

3. **Encoding & Scaling**
   - One-hot encoded categorical columns (`Sex`, `AgeGroup`) with `pd.get_dummies(..., drop_first=True, dtype=int)`.
   - **Train/Test Split:** 80/20 stratified split (`712` train, `179` test, `random_state=42`, `stratify=y`).
   - **Feature Scaling:** `StandardScaler` fitted on `X_train` and applied to `X_test`.

## Models Compared & Evaluation Results

| Model | Configuration | Test Accuracy |
| :--- | :--- | :---: |
| **Logistic Regression** | `max_iter=1000` | **82.12%** |
| **Decision Tree Classifier** | `random_state=42` | 78.21% |
| **Random Forest Classifier** | `n_estimators=100`, `random_state=42` | 77.09% |

**Logistic Regression Classification Report (`179` test samples):**
- **Class `0` (Not Survived, support `110`):** Precision `0.83`, Recall `0.89`, F1 `0.86`
- **Class `1` (Survived, support `69`):** Precision `0.80`, Recall `0.71`, F1 `0.75`

## Folder Structure

```text
Titanic/
├── README.md        # Detailed EDA, feature engineering, and model documentation
└── titanic.ipynb    # Kaggle notebook (EDA, cleaning, feature engineering, modeling)
```

## How to Run

Open [titanic.ipynb](titanic.ipynb) in Kaggle or Jupyter with `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn` installed, and point `pd.read_csv(...)` to your `train.csv`.
