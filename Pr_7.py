# Import all required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ====================== DATA PREPARATION ======================
# Load Boston Housing dataset
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

# Create DataFrame
feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
df = pd.DataFrame(data, columns=feature_names)
df['PRICE'] = target

# ====================== SIMPLE LINEAR REGRESSION ======================
# Using just one feature (RM - average number of rooms)
X_simple = df[['RM']].values
y = df['PRICE'].values

# Split data
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_simple, y, test_size=0.2, random_state=42)

# Train model
simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train_s)

# Predictions
y_pred_s = simple_model.predict(X_test_s)

# Evaluation
mse_s = mean_squared_error(y_test_s, y_pred_s)
r2_s = r2_score(y_test_s, y_pred_s)

# ====================== MULTIPLE LINEAR REGRESSION ======================
# Using all features
X_multi = df.drop('PRICE', axis=1).values

# Split data
X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y, test_size=0.2, random_state=42)

# Train model
multi_model = LinearRegression()
multi_model.fit(X_train_m, y_train_m)

# Predictions
y_pred_m = multi_model.predict(X_test_m)

# Evaluation
mse_m = mean_squared_error(y_test_m, y_pred_m)
r2_m = r2_score(y_test_m, y_pred_m)

# ====================== RESULTS ======================
print("\nSIMPLE LINEAR REGRESSION (RM only):")
print(f"Equation: PRICE = {simple_model.intercept_:.2f} + {simple_model.coef_[0]:.2f}*RM")
print(f"MSE: {mse_s:.2f}")
print(f"R²: {r2_s:.2f}")

print("\nMULTIPLE LINEAR REGRESSION (all features):")
print(f"Equation: PRICE = {multi_model.intercept_:.2f} + sum(coeff*feature)")
print(f"MSE: {mse_m:.2f}")
print(f"R²: {r2_m:.2f}")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': multi_model.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print("\nFEATURE IMPORTANCE (Multiple Regression):")
print(feature_importance)

# ====================== VISUALIZATION ======================
# Simple regression plot
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(X_test_s, y_test_s, color='blue', alpha=0.7)
plt.plot(X_test_s, y_pred_s, color='red', linewidth=2)
plt.title('Simple Regression: RM vs Price')
plt.xlabel('Average Rooms (RM)')
plt.ylabel('Price ($1000s)')

# Multiple regression actual vs predicted
plt.subplot(1, 2, 2)
plt.scatter(y_test_m, y_pred_m, color='green', alpha=0.7)
plt.plot([min(y_test_m), max(y_test_m)], [min(y_test_m), max(y_test_m)], 'k--')
plt.title('Multiple Regression: Actual vs Predicted')
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.tight_layout()
plt.show()

# ====================== PREDICTION EXAMPLE ======================
# Predict price for a new house (using multiple regression)
new_house = np.array([[
    0.02731,  # CRIM
    0.0,  # ZN
    7.07,  # INDUS
    0,  # CHAS
    0.469,  # NOX
    6.421,  # RM
    78.9,  # AGE
    4.9671,  # DIS
    2,  # RAD
    242,  # TAX
    17.8,  # PTRATIO
    396.9,  # B
    9.14  # LSTAT
]])

predicted_price = multi_model.predict(new_house)
print(f"\nPREDICTION FOR NEW HOUSE: ${predicted_price[0] * 1000:,.2f}")
