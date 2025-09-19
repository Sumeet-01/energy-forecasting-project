import matplotlib.pyplot as plt

def plot_consumption(df):
    df['consumption'].plot(figsize=(12,6), title="Energy Consumption")
    plt.xlabel('Time')
    plt.ylabel('Consumption')
    plt.show()