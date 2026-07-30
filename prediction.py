import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/trained_model.pkl")

# Load cleaned dataset
df = pd.read_csv("data/cleaned_used_device_data.csv")

# Features
X = df.drop("normalized_used_price", axis=1)

# Encode categorical columns
from sklearn.preprocessing import LabelEncoder

categorical_columns = ["device_brand", "os", "4g", "5g"]

for col in categorical_columns:
    encoder = LabelEncoder()
    X[col] = encoder.fit_transform(X[col])

# Take first mobile as sample
sample = X.iloc[[0]]

# Predict
prediction = model.predict(sample)

print("Predicted Used Price:", prediction[0])