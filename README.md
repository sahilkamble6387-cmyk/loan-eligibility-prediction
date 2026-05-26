# Loan Eligibility Prediction System

This project is a Loan Eligibility Prediction System that utilizes a Logistic Regression model to predict whether a loan application will be approved based on user input. The system includes a simple user interface for ease of use.

## Project Structure

```
loan-eligibility-prediction
├── src
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_testing.py
│   ├── ui.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Installation

To set up the project, follow these steps:

1. Clone the repository:
   ```
   git clone <repository-url>
   cd loan-eligibility-prediction
   ```

2. Create a virtual environment (optional but recommended):
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Run the model training script to train the Logistic Regression model:
   ```
   python src/model_training.py
   ```

2. Launch the user interface:
   ```
   python src/ui.py
   ```

3. Input the required data in the UI and submit to get the loan eligibility prediction.

## Functionality

- **Data Preprocessing**: Handles loading the dataset, managing missing values, encoding categorical variables, and scaling numerical features.
- **Model Training**: Implements the Logistic Regression model and saves the trained model for future predictions.
- **Model Testing**: Evaluates the model's performance on a test dataset and calculates accuracy and other metrics.
- **User Interface**: Provides a simple interface for users to input their data and view prediction results.
- **Utilities**: Contains helper functions for loading and saving files and other common tasks.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for details.