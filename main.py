
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras

# Synthetic Data Generation (replace with actual data loading in a real-world scenario)
def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    data = {
        'age': np.random.randint(18, 70, num_samples),
        'income': np.random.randint(20000, 150000, num_samples),
        'credit_score': np.random.randint(300, 850, num_samples),
        'debt_to_income': np.random.rand(num_samples) * 0.5,
        'loan_amount': np.random.randint(1000, 50000, num_samples),
        'default': np.random.randint(0, 2, num_samples) # 0: No Default, 1: Default
    }
    df = pd.DataFrame(data)
    return df

# Data Preprocessing
def preprocess_data(df):
    X = df[['age', 'income', 'credit_score', 'debt_to_income', 'loan_amount']]
    y = df['default']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test

# Local Model Training (Logistic Regression)
def train_local_model(X_train, y_train):
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    return model

# Model Evaluation
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    return accuracy, report

# Federated Averaging (Simplified - replace with a proper FL framework)
def federated_averaging(local_models):
    # In a real FL setting, this would involve securely averaging model weights
    # from multiple clients.  For simplicity, we just return the first model.
    return local_models[0]

# Simulate Federated Learning with 3 Clients
def simulate_federated_learning(num_clients=3):
    local_models = []
    for i in range(num_clients):
        print(f"Training Client {i+1}")
        df = generate_synthetic_data()
        X_train, X_test, y_train, y_test = preprocess_data(df)
        local_model = train_local_model(X_train, y_train)
        local_models.append(local_model)
        accuracy, report = evaluate_model(local_model, X_test, y_test)
        print(f"Client {i+1} Accuracy: {accuracy}")
        print(f"Client {i+1} Report:\n{report}")
        print("-" * 30)

    # Federated Averaging
    global_model = federated_averaging(local_models)
    print("Federated Learning Complete")

    # Evaluate Global Model (using data from the last client as a proxy)
    accuracy, report = evaluate_model(global_model, X_test, y_test)
    print(f"Global Model Accuracy: {accuracy}")
    print(f"Global Model Report:\n{report}")

# Main Execution
if __name__ == "__main__":
    simulate_federated_learning()