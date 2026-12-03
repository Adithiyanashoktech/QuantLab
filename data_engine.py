
import yfinance as yf
import pandas as pd
import numpy as np

from config import HISTORICAL_PERIOD


def download_asset(ticker, period=HISTORICAL_PERIOD):

    try:

        data = yf.download(
            ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False
        )

        if data.empty:
            print(f"No historical data: {ticker}")
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = ["Close", "Volume"]

        if not all(column in data.columns for column in required):
            return None

        data = data[required].copy()

        data["Close"] = pd.to_numeric(
            data["Close"],
            errors="coerce"
        )

        data["Volume"] = pd.to_numeric(
            data["Volume"],
            errors="coerce"
        )

        data.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        data.dropna(subset=["Close"], inplace=True)

        return data

    except Exception as error:

        print(f"Download error for {ticker}: {error}")

        return None


def download_multiple_assets(asset_dictionary):

    market_data = {}

    for category, tickers in asset_dictionary.items():

        print(f"\nDownloading {category}...")

        for ticker in tickers:

            data = download_asset(ticker)

            if data is not None and len(data) > 100:

                market_data[ticker] = data

                print(
                    f"Loaded {ticker}: "
                    f"{len(data)} observations"
                )

    return market_data
