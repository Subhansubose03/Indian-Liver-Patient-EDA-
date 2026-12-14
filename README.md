# 🩺 Indian Liver Patient Dataset (ILPD) — Exploratory Data Analysis

An end-to-end exploratory data analysis of the Indian Liver Patient Dataset, covering data cleaning, 15 analytical questions answered with statistical tests and visualizations, and a baseline machine learning comparison for classifying liver patients.

**Tech stack:** Python · Pandas · NumPy · Matplotlib · Seaborn · SciPy · Scikit-learn · Google Colab

---

## 📌 Project Overview

Liver disease is often detected late, and routine blood test markers (bilirubin, enzymes, proteins) are the first signals clinicians look at. This project explores how those markers, along with age and gender, differ between liver patients and non-patients, and tests whether they can be used to classify records.

**Objectives**
- Clean and validate the raw dataset (fix headers, remove duplicates, handle missing values)
- Answer 15 structured analytical questions using visualizations and statistical tests
- Build a baseline classification experiment and compare three models

---

## 📂 Dataset

- **Source file:** `Indian Liver Patient Dataset (ILPD).csv`
- **Raw size:** 583 records, 11 columns
- **After cleaning:** 570 records

| Column | Description |
|---|---|
| `age` | Age of the individual |
| `gender` | Male / Female |
| `tot_bilirubin` | Total bilirubin |
| `direct_bilirubin` | Direct bilirubin |
| `alkphos` | Alkaline phosphatase |
| `sgpt` | Alamine aminotransferase (ALT) |
| `sgot` | Aspartate aminotransferase (AST) |
| `tot_proteins` | Total proteins |
| `albumin` | Albumin |
| `ag_ratio` | Albumin/Globulin ratio |
| `is_patient` | Target: 1 = Liver patient, 2 = Non-liver patient |

---

## 🧹 Data Cleaning Steps

1. **Corrected misaligned column names** using the canonical ILPD schema
2. **Removed 13 exact duplicate records** (583 → 570)
3. **Handled missing values:** 4 missing `ag_ratio` values (0.69%) filled with the median
4. **Standardized types and categories:** numeric coercion, trimmed and title-cased gender, readable target labels (`Liver Patient` / `Non-Liver Patient`)
5. **Outlier investigation** with the IQR method across all numeric columns (bilirubin, enzymes and ALP showed the most outliers, kept as they are clinically plausible extreme values)
6. **Validated suspicious records:** flagged 3 rows where direct bilirubin exceeded total bilirubin
7. **Saved the cleaned dataset** as `ILPD_Cleaned.csv`

---

## 🔍 Key Findings

| # | Question | Finding |
|---|---|---|
| 1 | Age distribution | Mean age 44.85 years (median 45); largest group is 40–49 (125 individuals) |
| 2 | Gender representation | Males 75.44% (430), Females 24.56% (140) |
| 3 | Age groups with most patients | 70+ highest at 87.50%, but only 40 records, so interpret with caution; 50–59 follows at 79.17% |
| 4 | Class balance | 71.23% liver patients (406) vs 28.77% non-patients (164) |
| 5 | Gender vs patient status | Males 73.26% vs females 65.00% patients; difference **not statistically significant** (p = 0.077) |
| 6 | Age difference | Patients are older on average (46.27 vs 41.32 years); Mann–Whitney U p = 0.002 |
| 7 | Bilirubin | Total bilirubin mean 4.22 vs 1.11; direct bilirubin 1.95 vs 0.38 (patients vs non-patients), p < 0.001 |
| 8 | SGPT vs SGOT | Strong positive correlation (r = 0.792) |
| 9 | Albumin and A/G ratio | Lower in patients (albumin 3.06 vs 3.36; A/G 0.91 vs 1.03), p < 0.001 |
| 10 | Total proteins vs albumin | Strong positive correlation (r = 0.785) |
| 11 | Alkaline phosphatase | Higher in patients (mean 320.97 vs 219.43), p < 0.001 |
| 12 | Strongest correlation | Total and direct bilirubin (r ≈ 0.87) |
| 13 | Effect sizes (Cohen's d) | Direct bilirubin shows the largest difference between groups (d = 0.571); total proteins shows very little |
| 14 | PCA | First two components explain 53.25% of variance |
| 15 | ML model comparison | Random Forest achieved the highest F1-score (0.827) |

---

## 📊 Visualizations

### 1. Age distribution
![Age distribution](images/q01_age_distribution.png)

### 2. Gender distribution
![Gender distribution](images/q02_gender_distribution.png)

### 3. Patient proportion by age group
![Patient proportion by age group](images/q03_age_group_patients.png)

### 4. Liver patient vs non-patient distribution
![Class distribution](images/q04_class_distribution.png)

### 5. Gender vs patient status
![Gender vs patient status](images/q05_gender_vs_status.png)

### 6. Age by patient status
![Age by patient status](images/q06_age_by_status.png)

### 7. Total and direct bilirubin
![Bilirubin](images/q07_bilirubin.png)

### 8. SGPT vs SGOT
![SGPT vs SGOT](images/q08_sgpt_vs_sgot.png)

### 9. Albumin and A/G ratio
![Albumin and A/G ratio](images/q09_albumin_ag_ratio.png)

### 10. Total proteins vs albumin
![Total proteins vs albumin](images/q10_proteins_vs_albumin.png)

### 11. Alkaline phosphatase
![Alkaline phosphatase](images/q11_alkaline_phosphatase.png)

### 12. Correlation heatmap
![Correlation heatmap](images/q12_correlation_heatmap.png)

### 13. Effect sizes (Cohen's d)
![Cohen's d](images/q13_cohens_d.png)

### 14. PCA
![PCA](images/q14_pca.png)

### 15. Model comparison
![Model comparison](images/q15_model_comparison.png)

![Random Forest confusion matrix](images/q15_confusion_matrix.png)

![ROC curves](images/q15_roc_curves.png)

---

## 🤖 Machine Learning Experiment

A preliminary classification experiment using a scikit-learn pipeline:

- **Split:** 80/20 stratified train-test split (456 train / 114 test), `random_state=42`
- **Preprocessing:** median imputation (fitted on training data only), standardization, one-hot encoding for gender
- **Imbalance handling:** balanced class weights

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.728 | 0.917 | 0.679 | 0.780 | 0.801 |
| Decision Tree (max_depth=4) | 0.737 | 0.870 | 0.741 | 0.800 | 0.767 |
| Random Forest (300 trees) | 0.728 | 0.755 | 0.914 | **0.827** | 0.775 |

**Takeaways**
- Random Forest has the best F1 and recall, catching about 91% of actual patient records, at the cost of lower precision.
- Logistic Regression has the best ROC-AUC (0.801) and precision.
- The Random Forest recall on non-patients is low (0.27), so the model leans toward predicting "patient".

> ⚠️ **Disclaimer:** This is an exploratory analysis and a baseline experiment on a single train-test split, not a clinically validated diagnostic tool. It should not be used for medical decisions.

---

## 🚀 How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/Subhansubose03/Indian-Liver-Patient-EDA-.git
   cd Indian-Liver-Patient-EDA-
   ```
2. Install dependencies
   ```bash
   pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
   ```
3. Place the dataset (`Indian Liver Patient Dataset (ILPD).csv`) in the project folder. The notebook originally loads it from an uploaded `archive.zip` in Google Colab, so update the file path in the loading cell if you run it locally.
4. Open and run `Indian_Liver_Patient_EDA.ipynb`
   ```bash
   jupyter notebook Indian_Liver_Patient_EDA.ipynb
   ```

---

## 📁 Repository Structure

```
├── Indian_Liver_Patient_EDA.ipynb   # Full analysis notebook
├── ILPD_Cleaned.csv                 # Cleaned dataset
├── images/                          # Charts used in this README
└── README.md
```

---

## 👤 Author

**Subhansu Bose**
Data Analyst | Python · SQL · Power BI · Excel

- 💼 LinkedIn: [subhansu-bose](https://www.linkedin.com/in/subhansu-bose-576872246/)
- 🐙 GitHub: [Subhansubose03](https://github.com/Subhansubose03)
