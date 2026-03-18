import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
import joblib

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv ")

df.drop("customerID", axis=1, inplace=True)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"],errors='coerce')
df.dropna(inplace=True)

df["Churn"] = df["Churn"].map({"Yes":1, "No":0})

df = pd.get_dummies(df,drop_first=True)

X = df.drop("Churn",axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)  
print(classification_report(y_test, y_pred))

joblib.dump(model, "churn_model.pkl")   
joblib.dump(X.columns, "columns.pkl")

print("Model saved successfully")