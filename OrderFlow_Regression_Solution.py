import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

data = pd.read_csv("OrderFlow_Regression_Data (1).csv")
data["Fault_Count"] = data["Faults_Detected"].fillna("").apply(lambda x: len([v for v in x.split(";") if v]))
data["Requirement_Count"] = data["Requirements_Covered"].fillna("").apply(lambda x: len([v for v in x.split(";") if v]))

X = data[["Fault_Count", "Requirement_Count"]]
y = data["Exec_Time_min"]

model = LinearRegression()
model.fit(X, y)
pred = model.predict(X)

print("Regression equation:")
print(f"Execution_Time = {model.intercept_:.4f} + "
      f"{model.coef_[0]:.4f}*Fault_Count + "
      f"{model.coef_[1]:.4f}*Requirement_Count")
print(f"R2   = {r2_score(y, pred):.4f}")
print(f"MAE  = {mean_absolute_error(y, pred):.4f}")
print(f"RMSE = {mean_squared_error(y, pred) ** 0.5:.4f}")
