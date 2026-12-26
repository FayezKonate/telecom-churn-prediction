import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

X = df.drop(columns=["customerID", "Churn"])
y = (df["Churn"] == "Yes").astype(int)

num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", StandardScaler(), num),                       # same scale
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)  # text -> 0/1
])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
from sklearn.model_selection import cross_validate

for w in [None, "balanced"]:
    model.set_params(clf__class_weight=w)
    s = cross_validate(model, X_train, y_train, cv=5,
                       scoring=["recall", "precision"])
    print(w, s["test_recall"].mean(), s["test_precision"].mean())

model.set_params(clf__class_weight="balanced")
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))