import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

data = pd.read_csv("house_data.csv")

numeric_columns = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt"
]

Q1 = data[numeric_columns].quantile(0.25)
Q3 = data[numeric_columns].quantile(0.75)
IQR = Q3 - Q1

condition = ~(
    ((data[numeric_columns] < (Q1 - 1.5 * IQR)) |
     (data[numeric_columns] > (Q3 + 1.5 * IQR))).any(axis=1)
)

data = data[condition]

X = data[numeric_columns]
y = data["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Pipeline([
    (
        "regressor",
        GradientBoostingRegressor(
            n_estimators=200,
            random_state=42
        )
    )
])

model.fit(X_train, y_train)

prediction = model.predict(X_test)

mae = mean_absolute_error(y_test, prediction)
r2 = r2_score(y_test, prediction)

print("House Price Model Trained Successfully")
print("Records After IQR:", len(data))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 4))

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("model.pkl created successfully")