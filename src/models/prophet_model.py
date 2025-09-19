from prophet import Prophet
import pandas as pd

def train_prophet(df):
    prophet_df = df.reset_index().rename(columns={'index': 'ds', 'consumption': 'y'})
    model = Prophet()
    model.fit(prophet_df)
    return model

def predict_prophet(model, periods, freq='H'):
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)
    return forecast[['ds', 'yhat']]