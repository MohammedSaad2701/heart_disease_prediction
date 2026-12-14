# Heart disease classification and analysis

How does the choice of classifier affect which cases get missed? This project compares **15 classifiers and two tuned variants** on the same heart disease dataset. It also uses permutation importance and SHAP to examine how the tuned LightGBM model makes predictions.

[Open the executed notebook](notebooks/heart_disease_classification.ipynb) · [Compare all 17 runs](results/model_comparison.md) · [Run locally](#run-locally) · [Browse the figures](#exploratory-analysis)

## Results at a glance

**K-nearest neighbors (KNN)** made the fewest errors, correctly classifying 55 of 61 validation records. **Tuned LightGBM** detected one more positive case than KNN, at the cost of two additional false positives.

| Model | Accuracy | ROC-AUC | Recall | Precision | F1 | Missed positives | False positives |
|---|---:|---:|---:|---:|---:|---:|---:|
| KNN | **90.164%** | 0.915 | 0.875 | **0.933** | **0.903** | 4 | **2** |
| Tuned LightGBM | 88.525% | **0.938** | **0.906** | 0.879 | 0.892 | **3** | 4 |
| Linear discriminant analysis | 86.885% | 0.935 | 0.875 | 0.875 | 0.875 | 4 | 4 |
| Logistic regression | 85.246% | 0.927 | 0.844 | 0.871 | 0.857 | 5 | 4 |
| LightGBM | 83.607% | 0.916 | 0.812 | 0.867 | 0.839 | 6 | 4 |

Tuning LightGBM reduced missed positives from six to three while keeping false positives at four. Tuning logistic regression left all five reported metrics unchanged at the displayed precision. The [full comparison](results/model_comparison.md) includes the selected hyperparameters and results for every classifier.

## Run locally

The [notebook](notebooks/heart_disease_classification.ipynb) includes saved outputs, so you can read the analysis without installing anything. To rerun it, start in the repository root.

### 1. Create a Python environment

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -m venv venv` and `.\venv\Scripts\Activate.ps1` for the first two commands.

### 2. Check the dataset

The notebook expects `data/heart.csv`. Git excludes CSV files. If the file is missing, download the [303-row CSV used for this run](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv) and save it as `data/heart.csv`.

### 3. Open the notebook

```bash
python -m jupyter notebook notebooks/heart_disease_classification.ipynb
```

| Goal | Notebook sections to run |
|---|---|
| Reproduce all tables and plots | Choose **Restart Kernel and Run All Cells** |
| Try one classifier | Run section 1, then use the model index to select a cell in section 3 or 4 |
| Compare selected models | Run section 5 after the models you want to compare |
| Explain tuned LightGBM | Run sections 1, 4.2 and 6 in order |

The [standalone script](src/compare_models.py) runs a smaller comparison with different preprocessing. Use the notebook to reproduce the results above.

## Dataset and evaluation

The [data dictionary](data/README.md) describes the 13 predictors. The binary target encodes disease as `1` and no disease as `0`.

| Stage | Records | Method |
|---|---:|---|
| Input | 303 | 13 predictors and one target, with no missing values |
| Exploration | 296 | Exclude seven records with invalid `ca` or `thal` codes |
| Training | 242 | Split the full input using an 80/20 split and seed 42 |
| Validation | 61 | Evaluate every model on the same 32 positive and 29 negative records |

The 12 scikit-learn classifiers use pipelines that fit the scaler on training data. CatBoost, XGBoost and LightGBM use the original numeric features. Five-fold cross-validation on the training set selects logistic regression parameters by F1 and LightGBM parameters by accuracy.

## Exploratory analysis

The figures follow the notebook in execution order. The first eight use the 296 records retained for exploration.

### 1. Target distribution

The filtered sample contains 160 positive and 136 negative records.

![Counts of positive and negative records after filtering](results/figures/output1.png)

<details>
<summary><strong>2–5. Feature distributions, pairwise relationships and trends with age</strong></summary>

#### 2. Numerical features by target

![Distributions of age, cholesterol, resting blood pressure, maximum heart rate, ST depression and vessel count by target](results/figures/output2.png)

#### 3. Pairwise relationships

![Pairwise scatter plots and histograms for five numerical features, colored by target](results/figures/output3.png)

#### 4. Trends with age

![Cholesterol, resting blood pressure, maximum heart rate and ST depression plotted against age for each target group](results/figures/output4.png)

#### 5. Categorical features by target

![Counts for each category of seven predictors, grouped by target](results/figures/output5.png)

</details>

### 6–8. Feature associations

Among the six numerical features, vessel count (`ca`) and ST depression (`oldpeak`) have the strongest negative correlations with the recorded target. Maximum heart rate (`thalach`) has the strongest positive correlation.

| 6. Pearson correlations among numerical features | 7. Point-biserial correlations with the target |
|---|---|
| ![Pearson correlation matrix for six numerical features](results/figures/output6.png) | ![Vessel count and ST depression have negative correlations, while maximum heart rate has a positive correlation](results/figures/output7.png) |

<details>
<summary><strong>8. Cramér’s V for categorical features</strong></summary>

Cramér’s V measures the strength of association between categories without assigning a direction.

![Heatmap of associations between the categorical predictors and target](results/figures/output8.png)

</details>

## Model performance

### 9. ROC curves

The curves show how the true-positive and false-positive rates change as the classification threshold moves. Tuned LightGBM achieved the highest ROC-AUC at 0.938, followed by linear discriminant analysis at 0.935.

![ROC curves for all 17 model runs on the shared validation set](results/figures/output9.png)

### 10. Confusion matrices

Rows represent actual labels and columns represent predictions. The lower-left cell counts missed positives. The upper-right cell counts false positives.

![Confusion matrices for the 15 baseline classifiers and two tuned variants](results/figures/output10.png)

## Explaining tuned LightGBM

### 11. Permutation importance

Shuffling chest pain type (`cp`) produced the largest average drop in validation accuracy, followed by vessel count (`ca`). Each bar averages ten shuffles of one feature.

![Mean drop in validation accuracy after shuffling each feature](results/figures/output11.png)

### 12. Mean absolute SHAP values

SHAP ranks vessel count first and chest pain type second. The order can differ because SHAP measures the size of each feature’s contribution to the model output, while permutation importance here measures changes in classification accuracy.

![Vessel count, chest pain type and thal have the largest mean absolute SHAP values](results/figures/output12.png)

### 13. SHAP contributions by record

Each dot represents one validation record for a feature. Points to the right of zero push the model output toward class 1. Color represents the feature value. For categorical inputs, the colors reflect numeric codes and do not imply severity.

![SHAP beeswarm showing the direction and size of feature contributions across validation records](results/figures/output13.png)

## Limitations

- One record changes validation accuracy by about 1.64 percentage points, the entire gap between KNN and tuned LightGBM. Rankings may change with another split.
- The benchmark retained seven records with invalid feature codes to preserve the original split. A useful follow-up would repeat the comparison after applying the same filters used for exploration.
- All models share one validation set. The project has no independent test cohort or clinical validation. The explanations describe model behavior and do not establish causation.

This project is an educational classification study and should not be used for clinical decisions.
