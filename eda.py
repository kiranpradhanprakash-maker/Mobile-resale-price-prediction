import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/cleaned_used_device_data.csv")

# Dataset info
print(df.head())
print(df.describe())


# 1. Distribution of resale price

plt.figure(figsize=(8,5))
sns.histplot(df['normalized_used_price'], kde=True)
plt.title("Distribution of Used Mobile Price")
plt.xlabel("Used Price")
plt.ylabel("Count")
plt.show()
plt.close()


# 2. Top Mobile Brands

plt.figure(figsize=(10,5))

df['device_brand'].value_counts().head(10).plot(kind='bar')

plt.title("Top 10 Mobile Brands")
plt.xlabel("Brand")
plt.ylabel("Number of Phones")

plt.xticks(rotation=45)
plt.show()
plt.close()


# Top 10 Mobile Brands

plt.figure(figsize=(10,5))

df['device_brand'].value_counts().head(10).plot(kind='bar')

plt.title("Top 10 Mobile Brands")
plt.xlabel("Brand")
plt.ylabel("Number of Phones")

plt.xticks(rotation=45)
plt.savefig("images/top_brands.png")
plt.show()
plt.close()


# RAM vs Used Price

plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df,
    x="ram",
    y="normalized_used_price"
)

plt.title("RAM vs Used Mobile Price")
plt.xlabel("RAM")
plt.ylabel("Used Price")

plt.savefig("images/ram_vs_price.png")
plt.show()
plt.close()


# Days Used vs Used Price

plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df,
    x="days_used",
    y="normalized_used_price"
)

plt.title("Days Used vs Used Price")
plt.xlabel("Days Used")
plt.ylabel("Used Price")

plt.savefig("images/days_used_vs_price.png")
plt.show()
plt.close()