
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


def download_live_prices(tickers):

    prices = {}
    errors = {}

    for ticker in tickers:

        try:

            data = yf.download(
                ticker,
                period="1d",
                interval="1m",
                auto_adjust=True,
                progress=False,
                threads=False
            )

            if data.empty:
                errors[ticker] = "No intraday quote was returned."
                continue

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            if "Close" not in data.columns:
                errors[ticker] = "The quote response did not contain a close price."
                continue

            close = pd.to_numeric(
                data["Close"],
                errors="coerce"
            ).dropna()

            if close.empty or not np.isfinite(close.iloc[-1]) or close.iloc[-1] <= 0:
                errors[ticker] = "No valid intraday price was returned."
                continue

            quote_timestamp = pd.Timestamp(close.index[-1])

            if quote_timestamp.tzinfo is None:
                quote_timestamp = quote_timestamp.tz_localize("UTC")
            else:
                quote_timestamp = quote_timestamp.tz_convert("UTC")

            quote_age = (
                pd.Timestamp.now(tz="UTC") - quote_timestamp
            )

            if quote_age > pd.Timedelta(minutes=30):
                errors[ticker] = (
                    "The latest quote is more than 30 minutes old; "
                    "the bot will not trade on stale prices."
                )
                continue

            prices[ticker] = {
                "price": float(close.iloc[-1]),
                "timestamp": quote_timestamp.isoformat()
            }

        except Exception as error:
            errors[ticker] = str(error)

    return prices, errors
