
# Predicting Customer Churn Using Decision Trees (CRISP-DM)

## Project Overview
In the telecommunications industry, retaining existing customers is critical as subscribers frequently switch providers for better plans or pricing. This project applies the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** framework in Python to build a binary classification model that identifies customers at risk of churning (`1` = Churn, `0` = No Churn).

## Dataset
* **Size:** 1,000 customer records × 39 features
* **Features:** Includes customer demographics (`age`, `income`, `region`, `marital`, `ed`, `employ`, `retire`), account history (`tenure`, `custcat`), service subscriptions (`multline`, `internet`, `wireless`, `voice`, `ebill`), and billing metrics (`longmon`, `longten`, `equipmon`, `wiremon`, etc.).
* **Target Variable:** `churn` (`Y` / `N`)

## Key Exploratory Data Analysis (EDA) Findings
* **Tenure Distribution:** The largest customer segment falls within the **0–10 month** tenure range, while the **50–60 month** segment has the fewest customers.
* **Income Distribution:** Most customers fall within the **0–100** income bracket, with notable high-income outliers at **200–300+**.
* **Service Usage:** Fewer customers subscribe to multiple phone lines (`multline`) compared to single-line users.
* **Long-Distance Spending:** Monthly long-distance charges (`longmon`, mean: `11.16`) are relatively small compared to cumulative long-distance charges over a customer's tenure (`longten`, mean: `536.99`, max: `7,257.60`).

## Methodology (CRISP-DM)
1. **Business Understanding:** Defined telecom customer churn as a binary classification problem to support targeted retention strategies.
2. **Data Understanding:** Audited all 39 variables and generated summary statistics, histograms, countplots, and boxplots to inspect distributions and outliers.
3. **Data Preparation:** Cleaned features and split the dataset into training and testing sets using `train_test_split`.
4. **Modeling:** Trained a `DecisionTreeClassifier` in scikit-learn to predict customer churn.
5. **Evaluation:** Assessed model performance using a Confusion Matrix (`ConfusionMatrixDisplay`) and `classification_report` (precision, recall, F1-score, and accuracy).

## Model Results
*(Update these values with the final outputs from your notebook)*
* **Accuracy:** `[XX.X%]`
* **Precision (Churn):** `[0.XX]`
* **Recall (Churn):** `[0.XX]`
* **Key Takeaway:** `[1–2 sentences on which features mattered most or how the model performed]`

## Tools & Libraries
* **Environment:** Google Colab (Python)
* **Data Manipulation:** `pandas`
* **Visualization:** `seaborn`, `matplotlib`
* **Machine Learning:** `scikit-learn` (`DecisionTreeClassifier`, `train_test_split`, `confusion_matrix`, `classification_report`)

## How to Run
1. Click the **"Open in Colab"** badge at the top of the `.ipynb` file in this repository.
2. Upload `CutomerChurnData.csv` to your Google Drive and update the file path in the `pd.read_csv()` cell.
3. Run all cells sequentially to reproduce the visualizations and model evaluation.
