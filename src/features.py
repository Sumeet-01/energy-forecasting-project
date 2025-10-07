import pandas as pd
import os

# Paths
base_dir = os.path.dirname(os.path.abspath(__file__))
load_path = os.path.join(base_dir, '..', 'data', 'processed', 'Load_history_clean.csv')
temp_path = os.path.join(base_dir, '..', 'data', 'processed', 'temperature_history_clean.csv')
output_path = os.path.join(base_dir, '..', 'data', 'processed', 'Load_features_with_temp.csv')

# Load data
load_data = pd.read_csv(load_path)
temp_data = pd.read_csv(temp_path)

# Debugging: Print column names for both files
print("Load history columns:", load_data.columns)
print("Temperature history columns:", temp_data.columns)

# Create 'datetime' column in load_data if missing
if 'datetime' not in load_data.columns:
    load_data['datetime'] = pd.to_datetime(load_data[['year', 'month', 'day']])

# Create 'datetime' column in temp_data if missing
if 'datetime' not in temp_data.columns:
    temp_data['datetime'] = pd.to_datetime(temp_data[['year', 'month', 'day']])

# Aggregate hourly consumption data into a single 'consumption' column
load_data['consumption'] = load_data[['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'h7', 'h8', 'h9', 'h10',
                                      'h11', 'h12', 'h13', 'h14', 'h15', 'h16', 'h17', 'h18', 'h19',
                                      'h20', 'h21', 'h22', 'h23', 'h24']].sum(axis=1)

# Extract hour, dayofweek, and month features from datetime
load_data['hour'] = load_data['datetime'].dt.hour
load_data['dayofweek'] = load_data['datetime'].dt.dayofweek
load_data['month'] = load_data['datetime'].dt.month

# Merge temperature data with load data
features = pd.merge(load_data, temp_data[['datetime', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'h7', 'h8', 'h9',
                                          'h10', 'h11', 'h12', 'h13', 'h14', 'h15', 'h16', 'h17', 'h18', 'h19',
                                          'h20', 'h21', 'h22', 'h23', 'h24']],
                    on='datetime', how='left')

# Extract a single temperature feature (average of hourly temperatures)
features['temperature'] = temp_data[['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'h7', 'h8', 'h9', 'h10',
                                     'h11', 'h12', 'h13', 'h14', 'h15', 'h16', 'h17', 'h18', 'h19',
                                     'h20', 'h21', 'h22', 'h23', 'h24']].mean(axis=1)

# Add lag features
features['lag_1'] = features.groupby('zone_id')['consumption'].shift(1)
features['lag_24'] = features.groupby('zone_id')['consumption'].shift(24)

# Drop NA rows caused by lagging
features = features.dropna()

# Save processed features
features.to_csv(output_path, index=False)
print("Features saved to", output_path)