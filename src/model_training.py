import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from data_preprocessing import fit_save_preprocessor, preprocess_features

def train_model(data_path, preprocessor_path, model_path):
    # Load dataset
    df = pd.read_csv(data_path)
    
    # Drop Loan_ID as it's a unique identifier
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)
        
    # Split features and target
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status'].map({'Y': 1, 'N': 0}) # Map to binary
    
    # Split train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Fit and save the preprocessing pipeline using train features
    os.makedirs(os.path.dirname(preprocessor_path), exist_ok=True)
    fit_save_preprocessor(X_train, preprocessor_path)
    
    # Transform train features
    X_train_processed = preprocess_features(X_train, preprocessor_path)
    
    # Train Logistic Regression model
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_processed, y_train)
    
    # Save the model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    
    # Evaluate on training data
    train_preds = model.predict(X_train_processed)
    train_acc = accuracy_score(y_train, train_preds)
    print(f"Training Complete. Training Accuracy: {train_acc:.4f}")
    
    # Return split test data
    return X_test, y_test

if __name__ == "__main__":
    data_path = os.path.join("data", "loan_data.csv")
    preprocessor_path = os.path.join("model", "preprocessor.pkl")
    model_path = os.path.join("model", "loan_model.pkl")
    
    print("Starting training pipeline...")
    if not os.path.exists(data_path):
        print(f"Error: Dataset {data_path} not found! Please run generate_dataset.py first.")
    else:
        X_test, y_test = train_model(data_path, preprocessor_path, model_path)
        # Save split test set for testing script to use
        test_df = X_test.copy()
        test_df['Loan_Status'] = y_test
        os.makedirs("data", exist_ok=True)
        test_df.to_csv(os.path.join("data", "loan_test_data.csv"), index=False)
        print("Saved test split to data/loan_test_data.csv")