import pandas as pd

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(df.shape)          # (rows, columns)
print(df.head())         # first 5 rows
df.info()                # column types
print(df["Churn"].value_counts(normalize=True) * 100)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing = df["TotalCharges"].isna()
print(missing.sum())                              # number of blank cells
print(df.loc[missing, ["tenure", "TotalCharges"]])
df["TotalCharges"] = df["TotalCharges"].fillna(0)
print(df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100))