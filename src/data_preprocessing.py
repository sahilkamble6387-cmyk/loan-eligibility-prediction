import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_data(file_path):
    """Load dataset from CSV file."""
    return pd.read_csv(file_path)

def get_preprocessor(categorical_cols, numerical_cols):
    """Create preprocessing pipelines for numerical and categorical features."""
    numerical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_pipeline, numerical_cols),
            ('cat', categorical_pipeline, categorical_cols)
        ]
    )
    return preprocessor

def fit_save_preprocessor(X, preprocessor_path):
    """Fit the preprocessor on X and save it to disk."""
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(exclude=['object']).columns.tolist()

    preprocessor = get_preprocessor(categorical_cols, numerical_cols)
    preprocessor.fit(X)
    
    # Save the fitted preprocessor
    joblib.dump(preprocessor, preprocessor_path)
    return preprocessor

def preprocess_features(X, preprocessor_path):
    """Load fitted preprocessor and transform features."""
    preprocessor = joblib.load(preprocessor_path)
    return preprocessor.transform(X)