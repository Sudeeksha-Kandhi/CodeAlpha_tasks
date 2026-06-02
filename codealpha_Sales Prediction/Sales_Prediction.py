import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create images folder
os.makedirs("images", exist_ok=True)

# Load Dataset
df = pd.read_csv("advertising.csv")

# -----------------------
# DATA EXPLORATION
# -----------------------

print("First 5 Rows")
print(df.head())

print("\nDataset Info")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# Remove Missing Values
df.dropna(inplace=True)

# Save cleaned dataset
df.to_csv("Cleaned_Data.csv", index=False)

print("\nShape:", df.shape)

print("\nStatistics")
print(df.describe())

# -----------------------
# VISUALIZATIONS
# -----------------------

# Sales Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Sales'], bins=20)
plt.title("Sales Distribution")
plt.savefig("images/sales_distribution.png")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(6,5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("images/correlation_heatmap.png")
plt.show()

# TV vs Sales
plt.figure(figsize=(8,5))
sns.scatterplot(x='TV', y='Sales', data=df)
plt.title("TV Advertising vs Sales")
plt.savefig("images/tv_vs_sales.png")
plt.show()

# Radio vs Sales
plt.figure(figsize=(8,5))
sns.scatterplot(x='Radio', y='Sales', data=df)
plt.title("Radio Advertising vs Sales")
plt.savefig("images/radio_vs_sales.png")
plt.show()

# Newspaper vs Sales
plt.figure(figsize=(8,5))
sns.scatterplot(x='Newspaper', y='Sales', data=df)
plt.title("Newspaper Advertising vs Sales")
plt.savefig("images/newspaper_vs_sales.png")
plt.show()

# -----------------------
# MACHINE LEARNING
# -----------------------

X = df[['TV','Radio','Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# -----------------------
# EVALUATION
# -----------------------

print("\nModel Performance")

print("MAE :", mean_absolute_error(y_test, predictions))
print("MSE :", mean_squared_error(y_test, predictions))
print("R2 Score :", r2_score(y_test, predictions))

# Actual vs Predicted
plt.figure(figsize=(8,5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.savefig("images/actual_vs_predicted.png")
plt.show()

# Feature Importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

importance.sort_values(
    by='Coefficient',
    ascending=False
).plot(
    x='Feature',
    y='Coefficient',
    kind='bar'
)

plt.title("Feature Importance")
plt.savefig("images/feature_importance.png")
plt.show()

print("\nProject Completed Successfully")

print("""
Key Insights:
1. TV advertising has the highest impact on sales.
2. Radio advertising also contributes significantly.
3. Newspaper advertising has relatively lower influence.
4. Linear Regression can effectively predict future sales.
5. Businesses can optimize advertising budgets using this model.
""")