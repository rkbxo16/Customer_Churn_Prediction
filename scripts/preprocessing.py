import pandas as pd
import os

def load_data(path):
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(BASE_DIR, "data", "raw" ,"telco_churn.csv")
    df = pd.read_csv(file_path)
    return df
if __name__ == "__main__":
    df=load_data("telco_churn.csv")
    df["TotalCharges"]=pd.to_numeric(df["TotalCharges"], errors="coerce")
    df=df.dropna()
    df.drop("customerID", axis=1, inplace=True)
    df["Churn"]=df["Churn"].map({"Yes": 1, "No": 0})

    #Insights
    # Churn Distribution
    print(df["Churn"].value_counts())

    # Monthly charges vs Churn
    import matplotlib.pyplot as plt

    df.groupby("Churn")["MonthlyCharges"].mean().plot(kind="bar")
    plt.title("Monthly Charges vs Churn")
    plt.show()

    #Contract type vs Churn
    import seaborn as sns

    sns.countplot(x="Contract", hue="Churn", data=df)
    plt.show()

    #Tenure vs Churn
    sns.boxplot(x="Churn", y="tenure", data=df)
    plt.show()

    # Feature Scaling

    df = pd.get_dummies(df, drop_first=True)

    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

    #Average spend per month
    df["AvgCharges"] = df["TotalCharges"] / (df["tenure"] + 1)

    #Tenure group
    def tenure_group(x):
        if x < 12:
            return "New"
        elif x < 36:
            return "Mid"
        else:
            return "Loyal"
    df["TenureGroup"] = df["tenure"].apply(tenure_group)

    df = pd.get_dummies(df, columns=["TenureGroup"], drop_first=True)

    #High value customer
    df["HighValueCustomer"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)

    # Saving Cleaned dataset
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(BASE_DIR, "data", "processed", "clean_data.csv")
    df.to_csv(output_path, index=False)
