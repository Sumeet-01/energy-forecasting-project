import numpy as np
import tensorflow as tf
from tensorflow import keras

def build_lstm(input_shape):
    model = keras.Sequential([
        keras.layers.LSTM(64, input_shape=input_shape),
        keras.layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# Example usage (data preparation required)