# Heart disease model comparison

**KNN made the fewest errors** with 55 of 61 correct predictions. **Tuned LightGBM detected the most positive cases** and had the highest ROC-AUC. Compared with KNN, it caught one additional positive case and produced two additional false positives.

## Validation results

The [executed notebook](../notebooks/heart_disease_classification.ipynb) compares 15 baseline classifiers and 2 tuned variants. Rows are sorted by accuracy. **Bold** marks the best value in each column.

| Model | Accuracy (%) | ROC-AUC | Recall | Precision | F1 | False negatives | False positives |
|---|---:|---:|---:|---:|---:|---:|---:|
| K-Nearest Neighbors (KNN) | **90.164** | 0.915 | 0.875 | **0.933** | **0.903** | 4 | **2** |
| Tuned LightGBM | 88.525 | **0.938** | **0.906** | 0.879 | 0.892 | **3** | 4 |
| Linear Discriminant Analysis (LDA) | 86.885 | 0.935 | 0.875 | 0.875 | 0.875 | 4 | 4 |
| Gaussian Naive Bayes | 86.885 | 0.894 | 0.844 | 0.900 | 0.871 | 5 | 3 |
| Nu-Support Vector Classifier (Nu-SVC) | 86.885 | 0.932 | 0.844 | 0.900 | 0.871 | 5 | 3 |
| Support Vector Classifier (SVC) | 86.885 | 0.931 | 0.844 | 0.900 | 0.871 | 5 | 3 |
| Neural Network (MLP) | 85.246 | 0.902 | 0.812 | 0.897 | 0.852 | 6 | 3 |
| Tuned Logistic Regression | 85.246 | 0.927 | 0.844 | 0.871 | 0.857 | 5 | 4 |
| Logistic Regression | 85.246 | 0.927 | 0.844 | 0.871 | 0.857 | 5 | 4 |
| Random Forest | 83.607 | 0.920 | 0.844 | 0.844 | 0.844 | 5 | 5 |
| Quadratic Discriminant Analysis (QDA) | 83.607 | 0.917 | 0.750 | 0.923 | 0.828 | 8 | **2** |
| CatBoost | 83.607 | 0.921 | 0.844 | 0.844 | 0.844 | 5 | 5 |
| LightGBM | 83.607 | 0.916 | 0.812 | 0.867 | 0.839 | 6 | 4 |
| AdaBoost | 81.967 | 0.915 | 0.750 | 0.889 | 0.814 | 8 | 3 |
| XGBoost | 81.967 | 0.907 | 0.781 | 0.862 | 0.820 | 7 | 4 |
| Gradient Boosting | 78.689 | 0.904 | 0.781 | 0.806 | 0.794 | 7 | 6 |
| Decision Tree | 75.410 | 0.759 | 0.656 | 0.840 | 0.737 | 11 | 4 |

Accuracy measures the share of all predictions that were correct. Recall measures the share of actual positives detected. Precision measures the share of predicted positives that were correct. F1 is the harmonic mean of precision and recall. ROC-AUC measures how well a model ranks positives above negatives across thresholds.

False negatives are missed positive cases. False positives are negative cases flagged as positive. The counts were derived from accuracy, recall and class totals, then checked against precision and F1.

## What tuning changed

Both searches used five-fold cross-validation on the training set. The scores above come from the same held-out validation set for all models.

| Model | Search method | Selection metric | Parameters |
|---|---|---|---|
| Logistic Regression | Randomized search | F1 | `C=2.9933`, `penalty=l1`, fixed `solver=liblinear` |
| LightGBM | Grid search | Accuracy | `max_depth=5`, `min_child_samples=80`, `num_leaves=20` |

- **LightGBM** detected 29 positive cases after tuning, up from 26, while false positives stayed at 4. Accuracy rose by 4.92 percentage points and F1 increased from 0.844 to 0.892.
- **Logistic Regression** showed no change in any of the five metrics at the displayed precision.

## Evaluation setup and limits

- **Data** — The models used all 303 records and 13 predictors in the [dataset](../data/README.md). The exploratory analysis excluded seven rows with invalid codes. The model comparison retained those rows to preserve the original split.
- **Split** — An 80/20 split with seed 42 yielded 242 training and 61 validation records. The validation set contained 32 positives (`target = 1`) and 29 negatives.
- **Preprocessing** — The 12 scikit-learn classifiers used standardization fitted on training data. CatBoost, XGBoost and LightGBM used the original numeric features. The logistic regression search fitted the scaler within each training fold.
- **Interpretation** — One validation record changes accuracy by about 1.64 percentage points, the entire gap between KNN and tuned LightGBM. The ranking may change on another split. No independent test set was evaluated.

To reproduce the comparison, run sections 1, 3, 4 and 5 of the notebook in order. Section 5 includes ROC curves and confusion matrices.
