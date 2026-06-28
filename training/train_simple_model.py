import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv("data/train.csv")

# Select ONLY important features (production style)
features = ["LotArea", "OverallQual", "YearBuilt", "GrLivArea", "GarageCars"]

df = df[features + ["SalePrice"]]

# Handle missing values
df = df.fillna(0)

X = df[features]
y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/model.joblib")

print("Model trained and saved successfully!")
