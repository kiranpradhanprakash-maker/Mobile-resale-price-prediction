import pandas as pd

# Load dataset
df = pd.read_csv("data/used_device_data.csv")

# First 5 rows
print(df.head())

# Dataset information
print(df.info())

# Missing values
print(df.isnull().sum())

# data cleaning 
# Handle missing values

# Numeric columns ke missing values median se fill karenge
numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

# Check again
print(df.isnull().sum())


# Save cleaned data

df.to_csv("data/cleaned_used_device_data.csv", index=False)

print("Cleaned dataset saved successfully")