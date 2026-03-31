import os
import joblib
import pandas as pd

# paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "models", "churn_model.pkl")
data_path = os.path.join(BASE_DIR, "data", "processed", "clean_data.csv")

# load model
model = joblib.load(model_path)
print("Model loaded successfully!")

# load data
df = pd.read_csv(data_path)

# prepare features
X = df.drop("Churn", axis=1)

# take a sample
sample = X.iloc[0:1]

# predict
prediction = model.predict(sample)
print("PREDICTION")
# output
if prediction[0] == 1:
    print("Customer is likely to churn ")
else:
    print("Customer is likely to stay ")

# Churn Probability
prob = model.predict_proba(sample)

print("Churn Probability:", prob[0][1])