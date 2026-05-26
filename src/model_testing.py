import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from data_preprocessing import preprocess_features

def load_model_and_preprocessor(model_path, preprocessor_path):
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor

def evaluate_model(model, X_test_processed, y_test):
    y_pred = model.predict(X_test_processed)
    y_prob = model.predict_proba(X_test_processed)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    return accuracy, conf_matrix, class_report, roc_auc

def main(model_path, preprocessor_path, test_data_path):
    if not os.path.exists(test_data_path):
        print(f"Error: Test data file {test_data_path} not found! Please run model_training.py first.")
        return
        
    # Load test data
    test_df = pd.read_csv(test_data_path)
    X_test = test_df.drop('Loan_Status', axis=1)
    y_test = test_df['Loan_Status']
    
    # Load model and preprocessor
    model, preprocessor = load_model_and_preprocessor(model_path, preprocessor_path)
    
    # Preprocess test features
    X_test_processed = preprocess_features(X_test, preprocessor_path)
    
    # Evaluate
    accuracy, conf_matrix, class_report, roc_auc = evaluate_model(model, X_test_processed, y_test)
    
    print("\n==========================================")
    print("           MODEL TEST EVALUATION           ")
    print("==========================================")
    print(f"Accuracy Score:          {accuracy:.4f}")
    print(f"ROC-AUC Score:           {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(f"  True Negatives (Denied):  {conf_matrix[0][0]} | False Positives: {conf_matrix[0][1]}")
    print(f"  False Negatives:          {conf_matrix[1][0]} | True Positives (Approved): {conf_matrix[1][1]}")
    print("\nClassification Report:")
    print(class_report)
    print("==========================================")

if __name__ == "__main__":
    model_path = os.path.join("model", "loan_model.pkl")
    preprocessor_path = os.path.join("model", "preprocessor.pkl")
    test_data_path = os.path.join("data", "loan_test_data.csv")
    
    main(model_path, preprocessor_path, test_data_path)