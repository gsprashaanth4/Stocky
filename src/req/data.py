import yfinance as yf
import pandas as pd
import numpy as np

def download_stock(ticker, start="2000-01-01", end=None):

    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        actions=True,
        repair=False,
        keepna=True,
        prepost=False,
        rounding=False,
        progress=False,
        multi_level_index=False
    )

    if df is None or df.empty:
        raise RuntimeError(f"N/A for {ticker}")

    df.index.name = "Date"
    df = df.reset_index()

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
        "Dividends",
        "Stock Splits"
    ]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # making sure chrologically indexed data it is
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates found")

    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Dates are not chronological")

    # Validate OHLC prices.
    price_columns = ["Open", "High", "Low", "Close", "Adj Close"]

    missing_mask = df[price_columns].isna().any(axis=1)

    if missing_mask.any():
        print(f"Dropping {missing_mask.sum()} rows with missing OHLC values:")
        print(df.loc[missing_mask, ["Date"] + price_columns])

        df = df.loc[~missing_mask].reset_index(drop=True)

    if not np.isfinite(df[price_columns].to_numpy()).all():
        raise ValueError("Non-finite OHLC price values")

    if (df[price_columns] <= 0).any().any():
        raise ValueError("Non-positive OHLC prices")

    # Validate OHLC relationships.
    if (df["High"] < df["Low"]).any():
        raise ValueError("High price is below Low price")

    if (df["High"] < df[["Open", "Close"]].max(axis=1)).any():
        raise ValueError("High price is inconsistent with Open/Close")

    if (df["Low"] > df[["Open", "Close"]].min(axis=1)).any():
        raise ValueError("Low price is inconsistent with Open/Close")

    # Validate volume.
    if df["Volume"].isna().any():
        raise ValueError("Missing volume values")

    if (df["Volume"] < 0).any():
        raise ValueError("Negative volume values")

    # Validate corporate actions.
    action_columns = ["Dividends", "Stock Splits"]

    if df[action_columns].isna().any().any():
        raise ValueError("Missing corporate action values")

    if not np.isfinite(df[action_columns].to_numpy()).all():
        raise ValueError("Non-finite corporate action values")

    if (df["Dividends"] < 0).any():
        raise ValueError("Negative dividends")

    if (df["Stock Splits"] < 0).any():
        raise ValueError("Negative stock split values")

    return df