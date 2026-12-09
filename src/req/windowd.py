import numpy as np

FEATURES = [
    "Return1",
    "Return5",
    "Return20",
    "RPD10",
    "Volatility20",
    "RelativeVolume",
    "RSI14"
]

def create_observation_windows(data, window=20):

    market_data = data[FEATURES].to_numpy(dtype=np.float32)
    windows = []

    for i in range(window - 1, len(data)):
        observation = market_data[i - window + 1:i + 1]
        windows.append(observation.flatten())

    return np.asarray(windows, dtype=np.float32)