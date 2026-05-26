import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import preprocess_features

# Set page configuration
st.set_page_config(
    page_title="FinShield | Loan Eligibility Prediction System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling
st.markdown("""
<style>
    /* Main Layout Styling */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background-color: #0b0f19;
        color: #f8fafc;
    }
    
    /* Headers & Text */
    h1 {
        font-weight: 700;
        color: #38bdf8;
        letter-spacing: -0.5px;
    }
    h2, h3 {
        font-weight: 600;
        color: #e2e8f0;
    }
    
    /* Custom Card Design */
    .metric-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
    }
    
    /* Result Cards */
    .approved-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.25) 100%);
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 16px;
        padding: 30px;
        color: #ecfdf5;
        box-shadow: 0 8px 32px 0 rgba(16, 185, 129, 0.1);
    }
    
    .denied-card {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(220, 38, 38, 0.25) 100%);
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 16px;
        padding: 30px;
        color: #fef2f2;
        box-shadow: 0 8px 32px 0 rgba(239, 68, 68, 0.1);
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Buttons */
    div.stButton > button {
        background: linear-gradient(90deg, #0284c7 0%, #0369a1 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 10px 24px !important;
        transition: all 0.3s ease !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #0369a1 0%, #075985 100%) !important;
        box-shadow: 0 4px 12px rgba(3, 105, 161, 0.3) !important;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# File Paths
DATA_PATH = os.path.join("data", "loan_data.csv")
TEST_DATA_PATH = os.path.join("data", "loan_test_data.csv")
MODEL_PATH = os.path.join("model", "loan_model.pkl")
PREPROCESSOR_PATH = os.path.join("model", "preprocessor.pkl")

# Helper function to check if models exist
def check_models_exist():
    return os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH)

# Sidebar navigation
st.sidebar.markdown("<div style='text-align: center; padding: 20px 0;'><h2 style='color:#38bdf8; margin:0;'>🏦 FinShield</h2><p style='color:#64748b; font-size:14px; margin-top:5px;'>Loan Underwriting System</p></div>", unsafe_allow_html=True)
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["🏦 Application Predictor", "📊 Dataset Explorer", "⚙️ Model Evaluation"])

# Main header
st.markdown("<h1 style='text-align: left; margin-bottom: 20px;'>Loan Eligibility Prediction System</h1>", unsafe_allow_html=True)

# Check if model training is needed
if not check_models_exist():
    st.warning("⚠️ Training model files not found. The model must be trained to start prediction.")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🚀 Train Model Now"):
            with st.spinner("Training model on dataset..."):
                try:
                    # Run training pipeline
                    import subprocess
                    result = subprocess.run(["python", "src/model_training.py"], capture_output=True, text=True)
                    if result.returncode == 0:
                        st.success("🎉 Model trained and saved successfully!")
                        st.rerun()
                    else:
                        st.error(f"Training failed: {result.stderr}")
                except Exception as e:
                    st.error(f"Error executing training: {str(e)}")
    with col2:
        st.info("Click the button to automatically generate the dataset and train the Logistic Regression model.")
else:
    # ------------------ TAB 1: PREDICTOR ------------------
    if page == "🏦 Application Predictor":
        st.markdown("### Enter Applicant Details")
        st.markdown("Provide the required information below to evaluate loan eligibility in real-time.")

        # Create two primary columns for inputs
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("##### Personal & Professional Details")
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Marital Status", ["Married", "Single"], index=0)
            dependents = st.selectbox("Number of Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed?", ["No", "Yes"])
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"], index=1)
            age = st.slider("Applicant Age", min_value=18, max_value=80, value=35)

        with col2:
            st.markdown("##### Financial Details")
            applicant_income = st.number_input("Applicant Monthly Income ($)", min_value=0, max_value=100000, value=5000, step=100)
            coapplicant_income = st.number_input("Co-Applicant Monthly Income ($)", min_value=0, max_value=50000, value=1500, step=100)
            loan_amount = st.number_input("Requested Loan Amount ($ thousands)", min_value=5, max_value=1000, value=150, step=5)
            loan_term_months = st.selectbox("Loan Term (Months)", [360, 240, 180, 120, 84], index=0)
            
            st.markdown("##### Credit & Risk")
            credit_score = st.slider("Estimated Credit Score", min_value=300, max_value=850, value=720, help="Scores >= 650 generally represent a good credit history.")

        st.markdown("---")

        # Submit button
        if st.button("Submit & Predict Eligibility", use_container_width=True):
            # Map credit score to binary credit history
            credit_history = 1.0 if credit_score >= 650 else 0.0
            married_map = "Yes" if married == "Married" else "No"

            # Construct inputs DataFrame matching dataset structure
            input_dict = {
                "Gender": gender,
                "Married": married_map,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "Age": age,
                # Convert monthly inputs to annual/scale expected by the dataset
                "ApplicantIncome": int(applicant_income * 12),
                "CoapplicantIncome": int(coapplicant_income * 12),
                "LoanAmount": int(loan_amount),
                "Loan_Amount_Term": float(loan_term_months),
                "Credit_History": credit_history,
                "Property_Area": property_area
            }

            input_df = pd.DataFrame([input_dict])

            try:
                # Load preprocessor and model
                model = joblib.load(MODEL_PATH)
                
                # Preprocess input features
                input_processed = preprocess_features(input_df, PREPROCESSOR_PATH)
                
                # Make prediction
                prediction = model.predict(input_processed)[0]
                probabilities = model.predict_proba(input_processed)[0]
                approval_prob = probabilities[1]

                st.markdown("### Analysis Result")
                
                if prediction == 1:
                    # Approved UI
                    st.markdown(f"""
                    <div class="approved-card">
                        <h2 style='color:#10b981; margin-top:0;'>✓ Loan Application Pre-Approved</h2>
                        <p style='font-size:18px;'>Congratulations! Based on the submitted details, the applicant matches the criteria for loan approval.</p>
                        <hr style='border-color: rgba(16, 185, 129, 0.2);'>
                        <div style='display:flex; justify-content:space-between; font-size:16px;'>
                            <span><b>Approval Probability:</b> {approval_prob*100:.2f}%</span>
                            <span><b>Assessed Risk Level:</b> Low</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.success("Eligibility is strongly supported by the applicant's credit history and stable debt-to-income ratio.")
                else:
                    # Denied UI
                    st.markdown(f"""
                    <div class="denied-card">
                        <h2 style='color:#ef4444; margin-top:0;'>✗ Loan Application Denied</h2>
                        <p style='font-size:18px;'>The model predicts that this application does not meet the eligibility requirements at this time.</p>
                        <hr style='border-color: rgba(239, 68, 68, 0.2);'>
                        <div style='display:flex; justify-content:space-between; font-size:16px;'>
                            <span><b>Approval Probability:</b> {approval_prob*100:.2f}%</span>
                            <span><b>Assessed Risk Level:</b> High</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display actionable recommendations
                    st.markdown("<h4 style='margin-top:20px;'>Key Factors to Improve Eligibility:</h4>", unsafe_allow_html=True)
                    recs = []
                    if credit_score < 650:
                        recs.append("🔴 **Credit History Improvement**: The estimated credit score is in the subprime range. Improving the credit score above 650 (establishing good payment history) is the most critical factor.")
                    
                    # Calculate DTI
                    annual_payment = loan_amount / (loan_term_months / 12.0)
                    total_annual_income = (applicant_income + coapplicant_income) * 12 / 1000.0
                    dti = annual_payment / total_annual_income if total_annual_income > 0 else 999
                    
                    if dti > 0.4:
                        recs.append(f"🔴 **Debt-to-Income Ratio**: The calculated DTI is too high ({dti*100:.1f}%). Try reducing the requested loan amount or increasing co-applicant income to lower monthly liabilities below 40% of income.")
                    
                    if applicant_income < 3000:
                        recs.append("🟡 **Income Level**: The applicant's monthly income is relatively low. Adding a co-applicant with a stable income stream will lower risks.")
                        
                    if len(recs) == 0:
                        recs.append("🟡 **General Advice**: Review the requested loan amount and terms, or consider adding a guarantor to reduce loan default probabilities.")
                        
                    for rec in recs:
                        st.markdown(rec)

            except Exception as e:
                st.error(f"Error executing prediction: {str(e)}")

    # ------------------ TAB 2: DATASET EXPLORER ------------------
    elif page == "📊 Dataset Explorer":
        st.markdown("### Training Dataset Analytics")
        st.markdown("Visualize distributions and dependencies of features within the database.")
        
        if not os.path.exists(DATA_PATH):
            st.error("Dataset not found. Please run model training to generate files.")
        else:
            df = pd.read_csv(DATA_PATH)
            
            # Key statistics cards
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Records", f"{len(df)}")
            with col2:
                approved_pct = (df['Loan_Status'] == 'Y').mean() * 100
                st.metric("Average Approval Rate", f"{approved_pct:.1f}%")
            with col3:
                st.metric("Median Applicant Income", f"${df['ApplicantIncome'].median():,.2f}")
            with col4:
                st.metric("Median Loan Amount", f"${df['LoanAmount'].median()*1000:,.2f}")
                
            st.markdown("---")
            
            # Interactive Visualizations
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                st.markdown("##### Distribution of Applicant & Co-applicant Income")
                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                
                sns.histplot(df, x='ApplicantIncome', hue='Loan_Status', multiple='stack', palette=['#ef4444', '#10b981'], bins=30, ax=ax)
                ax.set_title("Applicant Income Distribution by Loan Status", color='white', fontsize=10)
                ax.set_xlabel("Applicant Annual Income ($)", color='white', fontsize=8)
                ax.set_ylabel("Count", color='white', fontsize=8)
                ax.tick_params(colors='white', labelsize=8)
                ax.spines['bottom'].color = '#475569'
                ax.spines['left'].color = '#475569'
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                st.pyplot(fig)
                
            with col_chart2:
                st.markdown("##### Credit History vs Loan Status (Crucial Factor)")
                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                
                # Pivot table for credit history vs status
                credit_status = pd.crosstab(df['Credit_History'], df['Loan_Status'], normalize='index') * 100
                credit_status.plot(kind='bar', stacked=True, color=['#ef4444', '#10b981'], ax=ax)
                
                ax.set_title("Approval Rate (%) by Credit History Status", color='white', fontsize=10)
                ax.set_xlabel("Credit History (1.0 = Good, 0.0 = Bad)", color='white', fontsize=8)
                ax.set_ylabel("Percentage (%)", color='white', fontsize=8)
                ax.set_xticklabels(["Bad", "Good"], rotation=0)
                ax.tick_params(colors='white', labelsize=8)
                ax.legend(["Denied", "Approved"], loc='lower left', framealpha=0.2, labelcolor='white')
                ax.spines['bottom'].color = '#475569'
                ax.spines['left'].color = '#475569'
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                st.pyplot(fig)
                
            # Additional analysis
            st.markdown("##### Sample Dataset Records")
            st.dataframe(df.head(10), use_container_width=True)

    # ------------------ TAB 3: MODEL EVALUATION ------------------
    elif page == "⚙️ Model Evaluation":
        st.markdown("### Model Diagnostics & Metrics")
        st.markdown("Evaluate how the trained Logistic Regression model performs on unseen test data.")
        
        if not os.path.exists(TEST_DATA_PATH):
            st.error("Test dataset not found. Please train the model first.")
        else:
            # Load test dataset
            test_df = pd.read_csv(TEST_DATA_PATH)
            X_test = test_df.drop('Loan_Status', axis=1)
            y_test = test_df['Loan_Status']
            
            # Load model and preprocessor
            model = joblib.load(MODEL_PATH)
            X_test_processed = preprocess_features(X_test, PREPROCESSOR_PATH)
            
            y_pred = model.predict(X_test_processed)
            y_prob = model.predict_proba(X_test_processed)[:, 1]
            
            # Calculate metrics
            from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
            
            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)
            cm = confusion_matrix(y_test, y_pred)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Test Accuracy", f"{acc:.2%}")
            with col2:
                st.metric("ROC-AUC Score", f"{auc:.4f}")
            with col3:
                st.metric("Model Algorithm", "Logistic Regression")
                
            st.markdown("---")
            
            # Charts
            col_metrics1, col_metrics2 = st.columns(2)
            
            with col_metrics1:
                st.markdown("##### Confusion Matrix")
                fig, ax = plt.subplots(figsize=(5, 4))
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                            xticklabels=['Denied', 'Approved'],
                            yticklabels=['Denied', 'Approved'],
                            annot_kws={"size": 12, "weight": "bold"}, ax=ax)
                
                ax.set_title("Confusion Matrix", color='white', fontsize=10)
                ax.set_xlabel("Predicted Label", color='white', fontsize=8)
                ax.set_ylabel("True Label", color='white', fontsize=8)
                ax.tick_params(colors='white', labelsize=8)
                
                st.pyplot(fig)
                
            with col_metrics2:
                st.markdown("##### ROC Curve (Receiver Operating Characteristic)")
                fig, ax = plt.subplots(figsize=(5, 4))
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                ax.plot(fpr, tpr, color='#38bdf8', lw=2, label=f'ROC Curve (AUC = {auc:.4f})')
                ax.plot([0, 1], [0, 1], color='#64748b', linestyle='--', label='Random Guess')
                
                ax.set_title("ROC Curve", color='white', fontsize=10)
                ax.set_xlabel("False Positive Rate", color='white', fontsize=8)
                ax.set_ylabel("True Positive Rate", color='white', fontsize=8)
                ax.tick_params(colors='white', labelsize=8)
                ax.legend(loc="lower right", labelcolor='white', framealpha=0.2)
                ax.spines['bottom'].color = '#475569'
                ax.spines['left'].color = '#475569'
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                st.pyplot(fig)
                
            st.markdown("##### Classification Report")
            # Parse classification report as a dictionary to display it in a nice table
            report_dict = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report_dict).transpose()
            st.table(report_df.iloc[:-3]) # Display precision, recall, f1-score for each class