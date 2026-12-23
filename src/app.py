import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --- Chemins du projet ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
screenshots_dir = os.path.join(project_root, "screenshots")

# --- CHOIX DU MODÈLE (doit être en haut) ---
st.set_page_config(page_title="Customer Churn Prediction Tool", layout="centered")
st.title("📉 Customer Churn Prediction Tool")
model_choice = st.selectbox("Choose Model", ["Logistic Regression", "Random Forest"])

# --- Charger le bon modèle (avec cache) ---
@st.cache_resource
def load_model(choice: str):
    filename = "model_lr.pkl" if choice == "Logistic Regression" else "model_rf.pkl"
    path = os.path.join(current_dir, filename)
    return joblib.load(path)

try:
    model = load_model(model_choice)
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# --- Inputs utilisateur ---
st.write("Enter customer details to predict if they will churn.")
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0)

# --- Dashboard dynamique ---
st.markdown("### 📊 Real-Time Insights")

if tenure < 12:
    st.warning("⚠️ **High Risk**: Customers with tenure < 12 months are more likely to churn.")
elif tenure > 24:
    st.success("✅ **Low Risk**: Long-term customers are more loyal.")

if monthly_charges > 80:
    st.warning("⚠️ **High Risk**: High monthly charges increase churn probability.")
elif monthly_charges < 50:
    st.success("✅ **Low Risk**: Affordable plans retain customers better.")

# --- Prédiction ---
if st.button("🔍 Predict Churn"):
    input_data = pd.DataFrame({
        "tenure": [tenure],
        "MonthlyCharges": [monthly_charges]
    })

    prediction = model.predict(input_data)[0]
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_data)[0][1]
        prob_text = f" Churn Probability: {probability:.2%}"
    else:
        prob_text = ""

    if prediction == 1:
        st.error(f"🚨 **Churn Alert!**{prob_text}")
    else:
        st.success(f"✅ **Stable Customer**.{prob_text}")

    if prediction == 1:
        if tenure < 12:
            st.write("💡 **Recommendation**: Offer a welcome discount or onboarding support.")
        if monthly_charges > 80:
            st.write("💡 **Recommendation**: Consider a loyalty discount or plan downgrade option.")

# --- Feature Importance (Explicabilité) ---
feature_path = os.path.join(current_dir, "feature_names.pkl")
if os.path.exists(feature_path):
    try:
        feature_names = joblib.load(feature_path)
        if hasattr(model, "coef_"):
            importance = np.abs(np.ravel(model.coef_[0]))
        elif hasattr(model, "feature_importances_"):
            importance = np.ravel(model.feature_importances_)
        else:
            importance = None

        if importance is not None and len(feature_names) == len(importance):
            feat_imp = (
                pd.DataFrame({"Feature": feature_names, "Importance": importance})
                .sort_values("Importance", ascending=False)
            )
            st.markdown("### 🔍 Why this prediction?")
            st.write("Top factors influencing the decision:")
            st.bar_chart(feat_imp.set_index("Feature").head(5))
        else:
            st.info("ℹ️ Feature importance shape does not match saved feature names.")
    except Exception:
        st.warning("⚠️ Feature importance not available.")

# --- Business Simulation (Discount) ---
st.markdown("### 💰 Business Scenario: Discount Impact")
discount = st.slider("Discount (%)", min_value=0, max_value=50, value=0, step=5)
new_monthly_charges = monthly_charges * (1 - discount / 100)
st.info(f"New Monthly Charges after {discount}% discount: ${new_monthly_charges:.2f}")

if st.button("🔄 Simulate with Discount"):
    if not hasattr(model, "predict_proba"):
        st.warning("⚠️ This model does not support probability simulation.")
    else:
        df_after = pd.DataFrame({"tenure": [tenure], "MonthlyCharges": [new_monthly_charges]})
        df_before = pd.DataFrame({"tenure": [tenure], "MonthlyCharges": [monthly_charges]})

        prob_after = model.predict_proba(df_after)[0][1]
        original_prob = model.predict_proba(df_before)[0][1]

        st.success(f"Churn Probability AFTER discount: {prob_after:.2%}")
        reduction = original_prob - prob_after
        if reduction > 0:
            st.write(f"✅ Discount reduces churn risk by {reduction:.2%}!")
        else:
            st.write("⚠️ Discount has no significant effect.")

# --- Dashboard statique ---
st.markdown("---")
st.header("📊 Dashboard: Key Insights")

def show_screenshot(filename: str, caption: str):
    img_path = os.path.join(screenshots_dir, filename)
    if os.path.exists(img_path):
        st.image(img_path, caption=caption, use_container_width=True)
    else:
        st.info(f"ℹ️ Image not found yet: `screenshots/{filename}`")

st.subheader("Tenure vs Churn")
show_screenshot("tenure_vs_churn.png", "Tenure vs Churn")

st.subheader("Monthly Charges Distribution")
show_screenshot("monthly_charges.png", "Monthly Charges Distribution")

st.markdown("### 💡 Business Recommendations")
st.write("""
- **Target customers with low tenure**: Offer welcome discounts or onboarding support.
- **Reduce monthly charges for high-risk customers**: Even a 10% discount can prevent churn.
- **Convert month-to-month contracts to annual plans**: Add incentives like free months.
""")