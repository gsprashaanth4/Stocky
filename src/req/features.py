import numpy as np
import pandas as pd

# the features to be computed for the observation
FEATURES = [
    "Return1",
    "Return5",
    "Return20",
    "RPD10",
    "Volatility20",
    "RelativeVolume",
    "RSI14"
]


def calculate_rsi(close, period=14):
    delta = close.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = pd.Series(np.nan, index=close.index)
    avg_loss = pd.Series(np.nan, index=close.index)

    # Initial averages: simple averages of first 14 changes.
    avg_gain.iloc[period] = gains.iloc[1:period + 1].mean()
    avg_loss.iloc[period] = losses.iloc[1:period + 1].mean()

    # Subsequent averages: Wilder smoothing.
    for i in range(period + 1, len(close)):

        avg_gain.iloc[i] = (
            avg_gain.iloc[i - 1] * (period - 1)
            + gains.iloc[i]
        ) / period

        avg_loss.iloc[i] = (
            avg_loss.iloc[i - 1] * (period - 1)
            + losses.iloc[i]
        ) / period

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    rsi.loc[(avg_loss == 0) & (avg_gain > 0)] = 100
    rsi.loc[(avg_loss == 0) & (avg_gain == 0)] = 50

    return rsi


def calculate_features(data):
    result = data.copy()

    price = result["Adj Close"]

    # Price-based features use dividend-and-split-adjusted prices.
    result["Return1"] = price.pct_change(1)
    result["Return5"] = price.pct_change(5)
    result["Return20"] = price.pct_change(20)

    ma10 = price.rolling(10).mean()

    result["RPD10"] = (price - ma10) / ma10

    result["Volatility20"] = (
        result["Return1"].rolling(20).std()
    )

    # Do not include today's volume in its own reference average.
    previous_avg_volume = (
        result["Volume"].rolling(20).mean().shift(1)
    )

    result["RelativeVolume"] = (
        result["Volume"] / previous_avg_volume
    )

    result["RSI14"] = calculate_rsi(price, 14)

    # Remove invalid values.
    result.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Retain only rows with all required features.
    result.dropna(subset=FEATURES, inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result