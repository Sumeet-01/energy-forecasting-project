import matplotlib.pyplot as plt
import numpy as np

def plot_predictions(true, predicted, title="Predictions vs Actual"):
    plt.figure(figsize=(10,5))
    plt.plot(true, label='Actual')
    plt.plot(predicted, label='Predicted')
    plt.title(title)
    plt.legend()
    plt.show()

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100