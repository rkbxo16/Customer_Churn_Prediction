from src.data_preprocessing import load_data, clean_data, preprocess_data
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.train_model import get_feature_importance

def run_pipeline():
    # Load data
    df = load_data("data/telco_customer_churn.csv")

    # Clean data
    df = clean_data(df)

    # Preprocess
    X, y = preprocess_data(df)

    # Train model
    model, X_test, y_test = train_model(X, y)

    # Evaluate
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    run_pipeline()