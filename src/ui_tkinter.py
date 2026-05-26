import os
import tkinter as tk
from tkinter import messagebox
import joblib
import pandas as pd
from data_preprocessing import preprocess_features

class LoanEligibilityApp:
    def __init__(self, master):
        self.master = master
        master.title("Loan Eligibility Prediction System (Desktop)")
        master.geometry("400x500")
        master.configure(bg="#f0f2f6")

        # Load model and preprocessor
        self.model_path = os.path.join("model", "loan_model.pkl")
        self.preprocessor_path = os.path.join("model", "preprocessor.pkl")

        self.title_label = tk.Label(master, text="Loan Eligibility Predictor", font=("Helvetica", 16, "bold"), bg="#f0f2f6", fg="#1e3d59")
        self.title_label.pack(pady=15)

        # Form fields
        self.create_label_entry("Applicant Income ($):", "income")
        self.create_label_entry("Age:", "age")
        self.create_label_entry("Credit Score (300-850):", "credit_score")
        self.create_label_entry("Loan Amount ($ thousands):", "loan_amount")

        # Dropdowns
        self.married_var = tk.StringVar(value="Yes")
        self.create_label("Married:")
        married_opt = tk.OptionMenu(master, self.married_var, "Yes", "No")
        married_opt.pack(pady=5)

        self.education_var = tk.StringVar(value="Graduate")
        self.create_label("Education:")
        education_opt = tk.OptionMenu(master, self.education_var, "Graduate", "Not Graduate")
        education_opt.pack(pady=5)

        self.predict_button = tk.Button(master, text="Predict Eligibility", command=self.predict, font=("Helvetica", 12, "bold"), bg="#17b978", fg="white", activebackground="#086972")
        self.predict_button.pack(pady=20)

        self.result_label = tk.Label(master, text="", font=("Helvetica", 12, "bold"), bg="#f0f2f6")
        self.result_label.pack(pady=10)

    def create_label(self, text):
        lbl = tk.Label(self.master, text=text, font=("Helvetica", 10), bg="#f0f2f6", fg="#17223b")
        lbl.pack(pady=2)

    def create_label_entry(self, label_text, var_name):
        self.create_label(label_text)
        var = tk.StringVar()
        setattr(self, f"{var_name}_var", var)
        entry = tk.Entry(self.master, textvariable=var, font=("Helvetica", 10))
        entry.pack(pady=2)

    def predict(self):
        try:
            income = float(self.income_var.get())
            age = int(self.age_var.get())
            credit_score = float(self.credit_score_var.get())
            loan_amount = float(self.loan_amount_var.get())

            if not os.path.exists(self.model_path) or not os.path.exists(self.preprocessor_path):
                messagebox.showerror("Error", "Model files not found. Please run model training first!")
                return

            # Construct dataframe matching dataset schema
            # We use defaults for missing inputs
            input_df = pd.DataFrame([{
                "Gender": "Male",
                "Married": self.married_var.get(),
                "Dependents": "0",
                "Education": self.education_var.get(),
                "Self_Employed": "No",
                "Age": age,
                "ApplicantIncome": income,
                "CoapplicantIncome": 0.0,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": 360.0,
                "Credit_History": 1.0 if credit_score >= 650 else 0.0,
                "Property_Area": "Semiurban"
            }])

            # Load models
            model = joblib.load(self.model_path)
            
            # Preprocess features
            input_processed = preprocess_features(input_df, self.preprocessor_path)
            
            # Predict
            prediction = model.predict(input_processed)
            probability = model.predict_proba(input_processed)[0][1]

            if prediction[0] == 1:
                result_text = f"Approved! (Probability: {probability*100:.1f}%)"
                self.result_label.config(text=result_text, fg="#17b978")
            else:
                result_text = f"Denied. (Probability: {probability*100:.1f}%)"
                self.result_label.config(text=result_text, fg="#ff5e62")

        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numerical values.")

if __name__ == "__main__":
    root = tk.Tk()
    app = LoanEligibilityApp(root)
    root.mainloop()
