import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# Paths
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, '..', 'data', 'processed', 'Load_features_with_temp.csv')
model_path = os.path.join(base_dir, '..', 'model.pkl')

# Load data
df = pd.read_csv(data_path)

# Define features and target
X = df[['hour', 'dayofweek', 'month', 'lag_1', 'lag_24', 'temperature']]
y = df['consumption']

# Split data (use last 20% as test set)
split = int(0.8 * len(df))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Train Random Forest with hyperparameter tuning
rf_model = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=0)
rf_model.fit(X_train, y_train)

# Save the trained model
joblib.dump(rf_model, model_path)
print(f"Model saved to {model_path}")

# Predict
y_pred_rf = rf_model.predict(X_test)

# Evaluate
mse_rf = mean_squared_error(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)
print("Random Forest Results:")
print(f"  Test MSE: {mse_rf:.2f}")
print(f"  Test MAE: {mae_rf:.2f}")
print(f"  Test R²: {r2_rf:.3f}")

# Visualization
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label='Actual', alpha=0.7)
plt.plot(y_pred_rf, label='Predicted', alpha=0.7)
plt.legend()
plt.title('Actual vs Predicted (Random Forest)')
plt.xlabel('Test Sample')
plt.ylabel('Consumption')
plt.show()