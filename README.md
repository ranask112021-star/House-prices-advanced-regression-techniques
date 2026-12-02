# House Prices - Advanced Regression Techniques

Predict residential home sale prices for the Kaggle House Prices competition.

## Dataset

Download `train.csv` and `test.csv` from the [Kaggle competition data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place both files in the project root. Competition data and generated submission/model files are intentionally excluded from this public repository.

## Project files

- `notebooks/eda.ipynb`: EDA, preprocessing, model comparison, validation, and submission generation
- `notebooks/saleprice_distribution.png`: original and log-transformed target distributions
- `notebooks/feature_relationships.png`: living-area and quality relationships to sale price
- `requirements.txt`: Python dependencies

## Workflow

1. Explore the target, missing values, and feature relationships.
2. Log-transform `SalePrice`, exclude `Id`, and filter four training outliers with `GrLivArea >= 4000`.
3. Use a leakage-safe preprocessing pipeline: median imputation for numeric columns, explicit missing categories, and one-hot encoding that handles unseen categories.
4. Compare Linear Regression, Ridge, Gradient Boosting, and ElasticNet on the same holdout split.
5. Refit ElasticNet on all filtered training rows, generate predictions, and save a Kaggle submission locally.

## Results

| Model | Holdout R² (log target) | Holdout RMSE (log target) |
|---|---:|---:|
| ElasticNet | **0.91152** | **0.11821** |
| Ridge | 0.90287 | 0.12385 |
| Gradient Boosting | 0.89881 | 0.12642 |
| Linear Regression | 0.89325 | 0.12985 |

The full-data ElasticNet submission achieved a Kaggle score of **0.13633**. Lower Kaggle scores are better.

## Setup and run

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

Open `notebooks/eda.ipynb` in Jupyter or VS Code and run all cells from a fresh kernel. The notebook reads the Kaggle CSV files from the project root and writes submission/model artifacts locally; those generated files are ignored by Git.
