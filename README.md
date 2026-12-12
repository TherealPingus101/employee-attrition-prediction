# Predicting Employee Attrition

This project compares Logistic Regression and CatBoost on the [Kaggle Predicting Employee Attrition competition](https://www.kaggle.com/competitions/playground-series-s6e12). The goal is to rank employees by how likely they are to leave using synthetic employee records. The best CatBoost run achieved **0.83566 validation ROC-AUC** and **0.83634 public leaderboard ROC-AUC**.

## Approach

- **Data checks:** Checked for missing values and duplicate IDs. About 18% of the training records were labeled as employees who left. I excluded the row ID from training and kept it to match predictions to the submission template.
- **Validation:** Used the same stratified 80/20 split (seed 42) for all three runs. I evaluated probability scores with ROC-AUC and reported local validation and public leaderboard scores separately.
- **Logistic Regression:** Built a baseline using standardized numeric features and one-hot encoded categorical features. Preprocessing was fitted on the training split only.
- **CatBoost:** Used categorical columns directly. After the 300-tree baseline, I tested a 1,500-tree configuration with a learning rate of 0.1 and a depth of 6.

## Results

| Model | Validation ROC-AUC | Kaggle public ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.83140 | 0.83264 |
| CatBoost (300 trees) | 0.83314 | 0.83433 |
| **CatBoost (1,500 trees)** | **0.83566** | **0.83634** |

The final CatBoost configuration improved ROC-AUC over Logistic Regression by **0.00426 on validation** and **0.00370 on the public leaderboard**. Tree count and learning rate changed together, so this comparison does not isolate the effect of either setting.

## Error analysis

Engineering appeared frequently among the most confidently wrong predictions, but it also made up about a third of the validation set. In a separate rerun, **13.3% of Engineering Managers who actually left** fell into the lowest-scored 10% of employees who left, compared with **10% overall**. This is an exploratory finding on one split; it needs to be checked on other splits before using it to guide changes. The dataset is synthetic, so these results do not establish why employees leave.

## Run locally

1. Install Python 3.11 and the dependencies: `python -m pip install pandas scikit-learn catboost jupyter`.
2. Download the competition files and place `train.csv`, `test.csv`, and `sample_submission.csv` in `data/`.
3. Open `logistic_reg.ipynb` for data checks and the baseline, or `catboost.ipynb` for the final CatBoost model. Run the notebook from top to bottom to evaluate the model and generate its submission CSV.
