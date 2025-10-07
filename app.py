import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Load model and data
base_dir = '.'
data_path = f"{base_dir}/data/processed/Load_features_with_temp.csv"
model_path = f"{base_dir}/model.pkl"

df = pd.read_csv(data_path)
rf_model = joblib.load(model_path)

# Ensure datetime column is in proper format
if 'datetime' not in df.columns:
    df['datetime'] = pd.to_datetime(df[['year', 'month', 'day']])
else:
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')

# App title
st.title("Energy Forecasting Dashboard")

# Sidebar for user inputs
st.sidebar.header("User Input")
zone_id = st.sidebar.selectbox("Select Zone ID", df['zone_id'].unique())
date = st.sidebar.date_input("Select Date", value=pd.Timestamp(df['datetime'].min()))

# Show some info about available data for user guidance
st.sidebar.markdown("---")
st.sidebar.write(f"Available dates: {df['datetime'].dt.date.min()} to {df['datetime'].dt.date.max()}")
st.sidebar.write(f"Available Zone IDs: {', '.join(map(str, df['zone_id'].unique()))}")

# Filter data based on Zone ID and Date
filtered_data = df[(df['zone_id'] == zone_id) & (df['datetime'].dt.date == date)].copy()

if not filtered_data.empty and 'consumption' in filtered_data.columns:
    feature_cols = ['hour', 'dayofweek', 'month', 'lag_1', 'lag_24', 'temperature']
    feature_cols = [col for col in feature_cols if col in filtered_data.columns]
    X = filtered_data[feature_cols]

    # Make predictions
    predictions = rf_model.predict(X)
    
    # Add predictions to the filtered_data for better alignment
    filtered_data = filtered_data.reset_index(drop=True)
    filtered_data['predicted'] = predictions

    # Check if we have hourly data (must have hour column AND varying hours AND varying consumption)
    has_varying_hours = 'hour' in filtered_data.columns and filtered_data['hour'].nunique() > 1
    has_varying_consumption = filtered_data['consumption'].nunique() > 1
    show_hourly = has_varying_hours and has_varying_consumption
    
    if show_hourly:
        # Group by hour and calculate means properly
        hourly_data = filtered_data.groupby('hour').agg({
            'consumption': 'mean',
            'predicted': 'mean'
        }).reset_index()
        
        # Display aggregated prediction
        st.subheader("Predicted Consumption")
        st.write(f"{hourly_data['predicted'].mean():,.2f} units")
        
        # Calculate accuracy metrics
        mae = np.mean(np.abs(hourly_data['consumption'] - hourly_data['predicted']))
        mape = np.mean(np.abs((hourly_data['consumption'] - hourly_data['predicted']) / hourly_data['consumption'])) * 100
        
        st.subheader("Model Performance")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Mean Absolute Error", f"{mae:.2f}")
        with col2:
            st.metric("Mean Absolute Percentage Error", f"{mape:.2f}%")
        
        # Plot hourly comparison
        st.subheader("Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot lines with better styling
        ax.plot(hourly_data['hour'], hourly_data['consumption'], 
               label='Actual', marker='o', linewidth=3, markersize=8, color='#1f77b4')
        ax.plot(hourly_data['hour'], hourly_data['predicted'], 
               label='Predicted', marker='s', linestyle='--', linewidth=3, markersize=8, color='#ff7f0e')
        
        # Improve plot appearance
        ax.set_xlabel("Hour of Day", fontsize=12, fontweight='bold')
        ax.set_ylabel("Energy Consumption (Units)", fontsize=12, fontweight='bold')
        ax.set_title("Actual vs Predicted Energy Consumption by Hour", fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='best')
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        
        # Set proper x-axis ticks
        ax.set_xticks(hourly_data['hour'])
        
        # Auto-scale y-axis with some padding
        y_min = min(hourly_data['consumption'].min(), hourly_data['predicted'].min())
        y_max = max(hourly_data['consumption'].max(), hourly_data['predicted'].max())
        y_range = y_max - y_min
        ax.set_ylim([y_min - 0.05 * y_range, y_max + 0.05 * y_range])
        
        # Add value annotations on points for better readability
        for i, row in hourly_data.iterrows():
            ax.annotate(f'{row["consumption"]:.0f}', 
                       (row['hour'], row['consumption']), 
                       textcoords="offset points", xytext=(0,10), ha='center', fontsize=8, alpha=0.8)
            ax.annotate(f'{row["predicted"]:.0f}', 
                       (row['hour'], row['predicted']), 
                       textcoords="offset points", xytext=(0,-15), ha='center', fontsize=8, alpha=0.8)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Show detailed data table
        if st.checkbox("Show Detailed Hourly Data"):
            display_data = hourly_data.copy()
            display_data['Error'] = display_data['consumption'] - display_data['predicted']
            display_data['Error %'] = (display_data['Error'] / display_data['consumption'] * 100).round(2)
            display_data = display_data.round(2)
            st.dataframe(display_data, use_container_width=True)
            
    else:
        # Handle non-hourly or non-varying data
        st.subheader("Predicted Consumption")
        st.write(f"{filtered_data['predicted'].mean():,.2f} units")
        
        # Check if this is actually uniform data
        if filtered_data['consumption'].nunique() == 1:
            st.info("📊 Note: All actual consumption values are identical for this date. This might be aggregated daily data or a data quality issue.")
        
        # Calculate accuracy metrics
        mae = np.mean(np.abs(filtered_data['consumption'] - filtered_data['predicted']))
        if filtered_data['consumption'].mean() != 0:
            mape = np.mean(np.abs((filtered_data['consumption'] - filtered_data['predicted']) / filtered_data['consumption'])) * 100
        else:
            mape = 0
        
        st.subheader("Model Performance")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Mean Absolute Error", f"{mae:.2f}")
        with col2:
            st.metric("Mean Absolute Percentage Error", f"{mape:.2f}%")
        
        # Plot comparison with proper indexing
        st.subheader("Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create proper x-axis (sequential indices)
        x_vals = range(len(filtered_data))
        
        # Use different colors and styles for better distinction
        ax.plot(x_vals, filtered_data['consumption'], 
               label='Actual', marker='o', linewidth=3, markersize=8, color='#1f77b4', alpha=0.8)
        ax.plot(x_vals, filtered_data['predicted'], 
               label='Predicted', marker='s', linestyle='--', linewidth=3, markersize=8, color='#ff7f0e', alpha=0.9)
        
        # Improve plot appearance
        ax.set_xlabel("Data Point Index", fontsize=12, fontweight='bold')
        ax.set_ylabel("Energy Consumption (Units)", fontsize=12, fontweight='bold')
        ax.set_title("Actual vs Predicted Energy Consumption", fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='best')
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        
        # Auto-scale y-axis with some padding - handle flat actual data case
        actual_min, actual_max = filtered_data['consumption'].min(), filtered_data['consumption'].max()
        pred_min, pred_max = filtered_data['predicted'].min(), filtered_data['predicted'].max()
        
        if actual_min == actual_max:  # Flat actual data
            # Use predicted range for scaling, center actual line
            y_center = actual_min
            y_range = max(pred_max - pred_min, abs(pred_max - y_center), abs(pred_min - y_center))
            if y_range == 0:
                y_range = y_center * 0.1  # 10% of the value as range
            ax.set_ylim([y_center - y_range * 0.6, y_center + y_range * 0.6])
        else:
            # Normal scaling
            y_min = min(actual_min, pred_min)
            y_max = max(actual_max, pred_max)
            y_range = y_max - y_min
            ax.set_ylim([y_min - 0.05 * y_range, y_max + 0.05 * y_range])
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Show detailed data table
        if st.checkbox("Show Detailed Data"):
            display_data = filtered_data[['datetime', 'consumption', 'predicted']].copy()
            if 'hour' in filtered_data.columns:
                display_data['hour'] = filtered_data['hour']
            display_data['Error'] = display_data['consumption'] - display_data['predicted']
            display_data['Error %'] = (display_data['Error'] / display_data['consumption'] * 100).round(2)
            # Round numerical columns
            numerical_cols = ['consumption', 'predicted', 'Error', 'Error %']
            for col in numerical_cols:
                if col in display_data.columns:
                    display_data[col] = display_data[col].round(2)
            st.dataframe(display_data, use_container_width=True)
            
        # Add data quality insights
        st.subheader("Data Quality Summary")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Data Points", len(filtered_data))
        with col2:
            st.metric("Unique Actual Values", filtered_data['consumption'].nunique())
        with col3:
            st.metric("Unique Predicted Values", filtered_data['predicted'].nunique())

else:
    st.warning("No data available for the selected parameters. Try another date or zone.")