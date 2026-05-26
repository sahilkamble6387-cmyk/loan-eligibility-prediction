import pandas as pd
import numpy as np
import os

def generate_loan_data(num_records=1000, random_seed=42):
    np.random.seed(random_seed)
    
    # Generate list of Loan IDs
    loan_ids = [f"LP{i:06d}" for i in range(1, num_records + 1)]
    
    # Categorical fields with probabilities
    gender = np.random.choice(["Male", "Female"], size=num_records, p=[0.8, 0.2])
    married = np.random.choice(["Yes", "No"], size=num_records, p=[0.65, 0.35])
    dependents = np.random.choice(["0", "1", "2", "3+"], size=num_records, p=[0.58, 0.17, 0.16, 0.09])
    education = np.random.choice(["Graduate", "Not Graduate"], size=num_records, p=[0.78, 0.22])
    self_employed = np.random.choice(["Yes", "No"], size=num_records, p=[0.14, 0.86])
    property_area = np.random.choice(["Urban", "Semiurban", "Rural"], size=num_records, p=[0.33, 0.38, 0.29])
    
    # Numeric fields
    # Income generated using log-normal distribution for realism (most people earn average, few earn high)
    applicant_income = np.random.lognormal(mean=8.5, sigma=0.6, size=num_records).astype(int)
    # Clamp applicant income between $1,500 and $80,000
    applicant_income = np.clip(applicant_income, 1500, 80000)
    
    # 55% of applicants have co-applicants
    has_coapplicant = np.random.choice([True, False], size=num_records, p=[0.55, 0.45])
    coapplicant_income = np.zeros(num_records)
    coapplicant_income[has_coapplicant] = np.random.lognormal(mean=7.6, sigma=0.5, size=sum(has_coapplicant)).astype(int)
    coapplicant_income = np.clip(coapplicant_income, 0, 20000)
    
    # Age of applicant
    age = np.random.randint(22, 65, size=num_records)
    
    # Loan amount (typically correlated with income, in thousands of dollars)
    total_income = applicant_income + coapplicant_income
    loan_amount = (total_income * np.random.uniform(1.5, 3.5, size=num_records) / 12).astype(int)
    # Clamp loan amount between 10 ($10,000) and 700 ($700,000)
    loan_amount = np.clip(loan_amount, 10, 700)
    
    # Loan amount term in months
    loan_term = np.random.choice([360, 180, 240, 120, 84], size=num_records, p=[0.85, 0.06, 0.04, 0.03, 0.02])
    
    # Credit history (1.0 = good history, 0.0 = bad history)
    # Most applicants have good history
    credit_history = np.random.choice([1.0, 0.0], size=num_records, p=[0.84, 0.16])
    
    # Underwriting logic with a bit of noise (logistic probability function)
    # Calculate log-odds of approval based on credit score, DTI, income, education, area
    # DTI estimate: Monthly Payment / Monthly Income
    # Monthly Payment estimated as: LoanAmount / (Term / 12)
    annual_payment = loan_amount / (loan_term / 12.0)
    dti = annual_payment / (total_income / 1000.0) # Income is yearly, loan_amount is in thousands
    
    # Base scoring formula
    score = (
        15.0 * (credit_history == 1.0) - 10.0 * (credit_history == 0.0)
        - 8.0 * (dti > 0.4) # High debt-to-income is bad
        + 1.5 * (education == "Graduate")
        + 1.0 * (property_area == "Semiurban") # slightly higher chance in semiurban
        - 1.5 * (property_area == "Rural")     # slightly lower in rural
        + 0.5 * (married == "Yes")             # marriage adds stability
        + np.random.normal(0, 1.5, size=num_records) # random noise
    )
    
    # Sigmoid function to get probabilities
    prob_approved = 1 / (1 + np.exp(-score))
    loan_status = np.where(prob_approved >= 0.5, "Y", "N")
    
    df = pd.DataFrame({
        "Loan_ID": loan_ids,
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "Age": age,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
        "Loan_Status": loan_status
    })
    
    return df

if __name__ == "__main__":
    print("Generating dataset...")
    df = generate_loan_data(1200) # Let's generate 1200 records
    
    # Create data folder if not exists
    os.makedirs("data", exist_ok=True)
    
    # Save dataset to CSV
    output_path = os.path.join("data", "loan_data.csv")
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully saved to {output_path}")
    print(f"Total records: {len(df)}")
    print(f"Class distribution:\n{df['Loan_Status'].value_counts(normalize=True)}")
