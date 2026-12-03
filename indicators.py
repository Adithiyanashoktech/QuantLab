
import pandas as pd
import numpy as np

from config import FEATURES


def calculate_indicators(data, include_unlabeled=False):

    df = data.copy()

    # Daily returns
    df["Return"] = df["Close"].pct_change()

    # Moving averages
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()

    # Historical volatility
    df["Volatility"] = (
        df["Return"].rolling(20).std()
    )

    # Relative Strength Index
    delta = df["Close"].diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(14).mean()
    avg_loss = losses.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    # Momentum
    df["Momentum"] = df["Close"].pct_change(10)

    # Volume changes
    df["Volume_Change"] = df["Volume"].pct_change()

    # Next-day return is used only as the supervised learning target.
    df["Next_Return"] = df["Return"].shift(-1)

    df["Target"] = (
        df["Next_Return"] > 0
    ).astype(int)

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    if include_unlabeled:
        return df.dropna(subset=FEATURES)

    return df.dropna()
