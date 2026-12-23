# 📉 Customer Churn Prediction Tool

A Machine Learning web application built with **Streamlit** to predict customer churn and provide actionable business insights and retention simulations.

## 🚀 Features

- **Model Selection:** Switch between **Logistic Regression** and **Random Forest** models.
- **Real-Time Risk Insights:** Instant warnings based on customer `tenure` and `MonthlyCharges`.
- **Churn Prediction & Probability:** Predicts whether a customer is likely to churn along with the exact probability.
- **Explainability (Feature Importance):** Visualizes the top factors influencing the prediction.
- **Discount Impact Simulator:** Test how offering a discount (%) reduces churn probability.
- **Key Insights Dashboard:** Visual analysis of tenure vs. churn and monthly charges distribution.

## 📁 Project Structure

```text
customer-churn-prediction/
├── notebooks/
│   ├── customer.csv
│   └── notebookschurn_analysis.ipynb
├── screenshots/
│   ├── interface.png
│   ├── monthly_charges.png
│   ├── prediction_result.png
│   └── tenure_vs_churn.png
├── src/
│   ├── app.py
│   ├── feature_names.pkl
│   ├── model_lr.pkl
│   └── model_rf.pkl
├── .gitignore
├── README.md
└── requirements.txt
```
## 📁 Model Files
The application loads the following serialized files located in src/:

- model_lr.pkl — Logistic Regression model

- model_rf.pkl — Random Forest model

- feature_names.pkl — Saved feature names (tenure, MonthlyCharges)

## ▶️ How to Run

Clone the repository and navigate into the project folder:
```bash
git clone [https://github.com/hamdinour266/customer-churn-prediction.git](https://github.com/hamdinour266/customer-churn-prediction.git)
cd customer-churn-prediction
```
1. **Install dependencies:**

```bash
pip install -r requirements.txt
```
2. **Run the Streamlit app:**
```bash
streamlit run src/app.py
```
## 📸 Screenshots

### Application Interface
![Application Interface](screenshots/interface.png)

### Prediction Result
![Prediction Result](screenshots/prediction_result.png)

### Tenure vs Churn
![Tenure vs Churn](screenshots/tenure_vs_churn.png)

### Monthly Charges Distribution
![Monthly Charges Distribution](screenshots/monthly_charges.png)

## 📈 Model Performance
Both Logistic Regression and Random Forest models were trained using *tenure* and *MonthlyCharges* as input features (saved with *scikit-learn==1.8.0*). Users can compare their predictions directly inside the web app.

## 💡 Business Recommendations
- Target customers with low tenure: Offer welcome discounts or onboarding support.

- Reduce monthly charges for high-risk customers: Even a 10% discount can prevent churn.

- Convert month-to-month contracts to annual plans: Add incentives like free months.
