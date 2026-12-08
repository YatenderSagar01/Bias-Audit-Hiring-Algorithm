# ⚖️ Bias Audit of a Hiring Algorithm

### Fairness Analysis and Explainable AI using IBM AI Fairness 360 and SHAP

## 📌 Project Overview

This project examines a machine learning-based hiring classifier to identify and reduce demographic bias in recruitment decisions.

It uses **IBM AI Fairness 360 (AIF360)** to measure fairness disparities across demographic groups and applies bias mitigation techniques to improve fairness.

Additionally, **SHAP (SHapley Additive exPlanations)** is used to explain individual hiring predictions and make model decisions more transparent.

## 🎯 Objectives

- Identify demographic bias in hiring decisions.
- Measure Demographic Parity and Equalized Odds.
- Apply Reweighing to reduce bias during model training.
- Apply Equalized Odds Post-processing to adjust predictions.
- Use SHAP to explain individual model decisions.
- Compare model performance and fairness before and after mitigation.

## 📂 Dataset Description

The project uses a hiring dataset containing 1,500 records and 11 columns.

| Feature | Description |
|---|---|
| Age | Candidate's age |
| Gender | Protected demographic attribute |
| EducationLevel | Candidate's education level |
| ExperienceYears | Years of experience |
| PreviousCompanies | Number of previous companies |
| DistanceFromCompany | Distance from workplace |
| InterviewScore | Interview performance |
| SkillScore | Candidate's skill assessment |
| PersonalityScore | Personality assessment |
| RecruitmentStrategy | Recruitment strategy |
| HiringDecision | Final hiring decision (Target) |

**Target Variable:** `HiringDecision`

- 0 = Not Hired
- 1 = Hired

**Protected Attribute:** `Gender`

Gender is retained for fairness auditing and excluded from the model's input features.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- IBM AI Fairness 360 (AIF360)
- SHAP
- Matplotlib
- Seaborn
- Google Colab

## ⚙️ Methodology

### 1. Data Preprocessing
- Load and inspect the dataset.
- Check missing values.
- Encode categorical variables.
- Separate features, target, and protected attribute.
- Split data into training, validation, and testing sets.
- Apply feature scaling.

### 2. Model Training

A Logistic Regression classifier is trained to predict hiring decisions.

### 3. Bias Detection using AIF360

The following fairness metrics are calculated:

**Demographic Parity (Statistical Parity Difference)**

Measures the difference in positive hiring prediction rates between demographic groups.

Ideal value: 0.

**Equalized Odds (Average Odds Difference)**

Measures disparities in true-positive and false-positive rates between demographic groups.

Ideal value: 0.

**Disparate Impact**

Measures the ratio of positive prediction rates between unprivileged and privileged groups.

Ideal value: 1.

### 4. Bias Mitigation

Two techniques are applied:

**Reweighing (Pre-processing)**

Assigns different weights to training samples to reduce demographic bias.

**Equalized Odds Post-processing**

Adjusts model predictions to reduce differences in error rates between demographic groups.

### 5. Explainable AI using SHAP

SHAP is used to:
- Identify important features influencing hiring decisions.
- Understand positive and negative feature contributions.
- Explain individual candidate predictions.
- Improve transparency for stakeholders.

## 🔄 Project Workflow

1. Dataset Loading
2. Data Preprocessing
3. Logistic Regression Model Training
4. Fairness Evaluation using AIF360
5. Bias Mitigation using Reweighing
6. Equalized Odds Post-processing
7. SHAP Explainability
8. Performance and Fairness Comparison

## 📊 Results and Evaluation

The project evaluates:

- Model Accuracy
- Statistical Parity Difference
- Average Odds Difference
- Disparate Impact
- Feature Importance using SHAP

Fairness metrics are compared before and after mitigation to evaluate whether demographic disparities have decreased.

*Actual experimental results should be added here after running the notebook.*

## 🚀 How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/YatenderSagar01/Bias-Audit-Hiring-Algorithm.git
```

### Step 2: Navigate to the project folder

```bash
cd Bias-Audit-Hiring-Algorithm
```

### Step 3: Install dependencies

```bash
pip install aif360 shap scikit-learn pandas numpy matplotlib seaborn
```

### Step 4: Run the notebook

Open `BiasAudit_Hiring_Algorithm.ipynb` in Jupyter Notebook or Google Colab.

Make sure the dataset `data.csv` is available in the working directory.

## 📁 Repository Structure

```text
Bias-Audit-Hiring-Algorithm/
│
├── BiasAudit_Hiring_Algorithm.ipynb
├── data.csv
└── README.md
```

## 🔮 Conclusion

This project demonstrates how fairness-aware machine learning techniques can help identify and mitigate demographic disparities in recruitment systems.

By combining IBM AI Fairness 360 with SHAP, the project promotes more transparent, explainable, and fairness-conscious hiring decisions.

**Note:** Fairness metrics are diagnostic tools and do not independently establish that a hiring system is unbiased or legally compliant.

## 👨‍💻 Author

**Yatender Sagar**

B.Tech – Computer Science and Engineering (AI & ML)

[GitHub Profile](https://github.com/YatenderSagar01)

---

⭐ If you find this project useful, consider giving the repository a star!
