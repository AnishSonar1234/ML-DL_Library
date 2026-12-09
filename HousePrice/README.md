# Ames Housing Price Prediction (`HousePrice`)

A leakage-safe tabular regression pipeline on the **Ames Housing** dataset (`1,460` rows, `81` columns) predicting `SalePrice` using domain-aware missing-value imputation, engineered housing features, and tree-based ensemble models.

## Model & Pipeline Architecture

1. **Domain-Aware Missing-Value Cleaning**
   - **Absent Categorical Features (`"None"`):** `Alley`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`, `FireplaceQu`, `GarageType`, `GarageFinish`, `GarageQual`, `GarageCond`, `PoolQC`, `Fence`, `MiscFeature`, and `MasVnrType` are filled with `"None"` rather than mode imputation.
   - **Absent Numeric Structures (`0`):** `MasVnrArea`, `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `BsmtFullBath`, `BsmtHalfBath`, `GarageCars`, and `GarageArea` are filled with `0`.
   - **Neighborhood-Aware Imputation:** `LotFrontage` is imputed with the `Neighborhood` median, falling back to the global median.
   - **Type Correction:** `MSSubClass` is cast to `string` so it is treated as a nominal category rather than a continuous number.

2. **Feature Engineering**
   - `TotalSF`: Total livable + basement square footage (`TotalBsmtSF` + `1stFlrSF` + `2ndFlrSF`)
   - `TotalBathrooms`: `FullBath + 0.5 * HalfBath + BsmtFullBath + 0.5 * BsmtHalfBath`
   - `TotalPorchSF`: Sum of `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`
   - `HouseAgeAtSale`: `YrSold - YearBuilt`
   - `YearsSinceRemodel`: `YrSold - YearRemodAdd`

3. **Leakage-Safe Preprocessing (`ColumnTransformer`)**
   - **Target Transformation:** `y = np.log1p(SalePrice)` (aligns RMSE on the log scale with competition RMSLE).
   - **Split:** 80/20 train/validation split (`1,168` train, `292` validation, `random_state=42`) across `84` features (`40` numeric, `14` ordinal, `30` nominal).
   - **Numeric Pipeline:** `SimpleImputer(strategy="median")`
   - **Ordinal Pipeline:** `SimpleImputer(strategy="most_frequent")` → `OrdinalEncoder` with explicit quality/exposure orderings (`ExterQual`, `BsmtQual`, `KitchenQual`, `PoolQC`, etc.)
   - **Nominal Pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`

4. **Models Compared & Validation Results**

| Model | Hyperparameters | Log_RMSE (RMSLE) | MAE ($) | RMSE ($) | R² (Log Target) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoostingRegressor** | `learning_rate=0.05`, `max_iter=300`, `l2_regularization=1.0` | **0.136352** | **16,213.21** | 28,818.31 | **0.900372** |
| **ExtraTreesRegressor** | `n_estimators=500`, `min_samples_leaf=2`, `max_features=0.8` | 0.142937 | 16,310.23 | **26,809.30** | 0.890515 |
| **RandomForestRegressor** | `n_estimators=500`, `min_samples_leaf=2`, `max_features=0.8` | 0.144858 | 17,004.99 | 29,880.06 | 0.887552 |

## Folder Structure

```text
HousePrice/
├── README.md            # Detailed pipeline and model documentation
└── housepriced.ipynb    # Kaggle notebook (EDA, cleaning, preprocessing, modeling)
```

## How to Run

Open [housepriced.ipynb](housepriced.ipynb) in Jupyter / Kaggle and update `DATA_PATH` to point to your local or Kaggle `train.csv`:
```python
DATA_PATH = Path("/kaggle/input/competitions/house-prices-advanced-regression-techniques/train.csv")
```
