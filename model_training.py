import pandas as pd
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
# Load cleaned dataset
df = pd.read_csv("data/cleaned_used_device_data.csv")

# Dataset check
print(df.head())
print(df.shape)


# Separate features and target

X = df.drop("normalized_used_price", axis=1)
y = df["normalized_used_price"]
from sklearn.model_selection import train_test_split

print("Features:")
print(X.head())

print("\nTarget:")
print(y.head())


# Encode categorical columns

encoder = LabelEncoder()

categorical_columns = ["device_brand", "os", "4g", "5g"]

for col in categorical_columns:
    X[col] = encoder.fit_transform(X[col])

print(X.head())


# Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# Train Linear Regression Model

model = LinearRegression()

model.fit(X_train, y_train)

print("Model trained successfully!")



# Make Predictions

y_pred = model.predict(X_test)

# Evaluation

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("MAE :", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Save Model

joblib.dump(model, "models/trained_model.pkl")

print("Model saved successfully!")