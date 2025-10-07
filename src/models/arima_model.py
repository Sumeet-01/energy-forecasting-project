from statsmodels.tsa.arima.model import ARIMA

def train_arima(df, order=(1,1,1)):
    model = ARIMA(df['consumption'], order=order)
    model_fit = model.fit()
    return model_fit

def predict_arima(model_fit, steps):
    return model_fit.forecast(steps=steps)