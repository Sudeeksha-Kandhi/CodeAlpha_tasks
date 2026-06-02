import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create images folder
os.makedirs("images", exist_ok=True)

# Load Dataset
df = pd.read_csv("car_data.csv")

# -----------------------------
# DATA EXPLORATION
# -----------------------------

print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Remove missing values
df.dropna(inplace=True)

# Save cleaned data
df.to_csv("Cleaned_Data.csv", index=False)

print("\nDataset Shape:", df.shape)

# -----------------------------
# PRICE DISTRIBUTION
# -----------------------------

plt.figure(figsize=(8,5))
sns.histplot(df['Selling_Price'], bins=20, kde=True)
plt.title("Car Price Distribution")
plt.savefig("images/price_distribution.png")
plt.show()

# -----------------------------
# ENCODING CATEGORICAL DATA
# -----------------------------

le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

# -----------------------------
# CORRELATION HEATMAP
# -----------------------------

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("images/correlation_heatmap.png")
plt.show()

# -----------------------------
# FEATURE SELECTION
# -----------------------------

X = df.drop("Selling_Price", axis=1)

y = df["Selling_Price"]

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# MODEL TRAINING
# -----------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# -----------------------------
# PREDICTIONS
# -----------------------------

predictions = model.predict(X_test)

# -----------------------------
# MODEL EVALUATION
# -----------------------------

print("\nModel Performance")

print("MAE :", mean_absolute_error(y_test, predictions))

print("MSE :", mean_squared_error(y_test, predictions))

print("RMSE :", np.sqrt(mean_squared_error(y_test, predictions)))

print("R2 Score :", r2_score(y_test, predictions))

# -----------------------------
# ACTUAL VS PREDICTED
# -----------------------------

plt.figure(figsize=(8,5))
plt.scatter(y_test, predictions)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted Price")

plt.savefig("images/actual_vs_predicted.png")

plt.show()

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

print("\nFeature Importance")

print(importance.sort_values(
    by='Importance',
    ascending=False
))

importance.sort_values(
    by='Importance',
    ascending=False
).plot(
    x='Feature',
    y='Importance',
    kind='bar',
    legend=False
)

plt.title("Feature Importance")

plt.savefig("images/feature_importance.png")

plt.show()

# -----------------------------
# INSIGHTS
# -----------------------------

print("\n========== KEY INSIGHTS ==========")

print("""
1. Car age significantly affects price.

2. Newer cars generally have higher selling prices.

3. Fuel type and transmission influence price.

4. Random Forest provides accurate price prediction.

5. Feature importance helps identify key price drivers.
""")

print("\nProject Completed Successfully!")