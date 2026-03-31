-->Customer Churn Prediction Project

    This project builds a machine learning model to predict customer churn, helping businesses identify high-risk customers and take proactive retention actions.

📊 Project Overview

    Customer churn is a critical problem for subscription-based businesses.

The objective of this project is to:

    Predict whether a customer will churn
    Identify key factors influencing churn
    Provide actionable business recommendations

🛠 Tools & Technologies

    Python (Pandas, NumPy, Matplotlib, Seaborn)
    Scikit-learn (Machine Learning)
    Joblib (Model persistence)

🔄 Workflow
    
    Data Cleaning
    Converted data types (e.g., TotalCharges)
    Handled missing values
    Removed irrelevant columns
    Feature Engineering
    Created new features (e.g., average charges, tenure groups)
    Encoded categorical variables
    Scaled numerical features
    Model Building
    Logistic Regression
    Random Forest (final model)
    Model Evaluation
    Confusion Matrix
    Accuracy
    Precision & Recall
    Prediction
    Saved trained model
    Loaded model to predict new customer churn

📈 Exploratory Data Analysis (EDA)

🔍 Key Insights

    Customers on month-to-month contracts have the highest churn.
    Higher monthly charges are linked to increased churn.
    New customers (low tenure) are more likely to leave.
    Customers without add-on services churn more.
    Electronic check users show higher churn rates.

🤖 Model Performance
    
    Random Forest outperformed Logistic Regression in predicting churn.
    The model achieved strong accuracy and effectively identified high-risk customers.
    High recall ensures most churn-prone customers are correctly detected.

🔍 Key Drivers of Churn
 
    Contract type
    Monthly charges
    Tenure
    Service usage

💡 Business Recommendations

    Encourage long-term contracts with incentives
    Offer discounts or bundles for high-paying customers
    Improve onboarding experience for new customers
    Promote value-added services to increase engagement
    Incentivize automatic payment methods

📁 Project Structure

    Customer_churn_project/
    ├── data/
    │   ├── raw/
    │   └── processed/clean_data.csv
    ├── scripts/
    │   ├── preprocessing.py
    │   ├── train_model.py
    │   └── predict.py
    ├── models/
    │   └── churn_model.pkl
    ├── README.md
    ├── requirements.txt
    └── .gitignore

Note: 
    
    Raw dataset is not included. The processed dataset is provided for reproducibility.


▶️ How to Run

# Step 1: Preprocess data
    python scripts/preprocessing.py

# Step 2: Train model
    python scripts/train_model.py

# Step 3: Make predictions
    python scripts/predict.py

💼 Skills Demonstrated

    Data Cleaning & Preprocessing
    Feature Engineering
    Machine Learning (Classification)
    Model Evaluation
    Model Deployment (basic)
    Business Insight Generation

🧠 Summary
    
    This project demonstrates the ability to build a complete machine learning pipeline, from raw data to predictive insights, enabling data-driven decision-making for customer retention.