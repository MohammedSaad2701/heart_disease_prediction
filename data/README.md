# Data
**Source:** UCI Cleveland Heart Disease dataset (`heart.csv`, Kaggle *heart-disease*). Place it in this folder.

- 303 rows × 14 columns (13 features + `target`), no missing values
- 7 faulty rows removed (`ca` = 4, `thal` = 0) → **296 rows**
- Target is balanced: ~54% disease, ~46% no disease

| Original | Renamed | Meaning |
|---|---|---|
| `age` | age | Age in years |
| `sex` | sex | female / male |
| `cp` | chest_pain_type | typical angina, atypical angina, non-anginal pain, asymptomatic |
| `trestbps` | resting_blood_pressure | Resting blood pressure (mm Hg) |
| `chol` | cholesterol | Serum cholesterol (mg/dl) |
| `fbs` | fasting_blood_sugar | Fasting blood sugar > 120 mg/dl |
| `restecg` | resting_electrocardiogram | Resting ECG result |
| `thalach` | max_heart_rate_achieved | Maximum heart rate achieved |
| `exang` | exercise_induced_angina | Exercise-induced angina (yes / no) |
| `oldpeak` | st_depression | ST depression induced by exercise |
| `slope` | st_slope | Slope of the peak exercise ST segment |
| `ca` | num_major_vessels | Number of major vessels (0–3) colored by fluoroscopy |
| `thal` | thalassemia | normal, fixed defect, reversible defect |
| `target` | target | 1 = heart disease, 0 = no heart disease |
