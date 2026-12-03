
import pandas as pd

from portfolio import build_daily_portfolio

from config import (
    INITIAL_CAPITAL,
    TRANSACTION_COST
)


def run_backtest(asset_predictions):

    if not asset_predictions:
        raise ValueError("No valid model predictions.")

    combined = pd.concat(
        asset_predictions,
        ignore_index=True
    )

    combined["Date"] = pd.to_datetime(
        combined["Date"]
    )

    combined.sort_values(
        "Date",
        inplace=True
    )

    equity = INITIAL_CAPITAL

    previous_weights = {}

    history = []

    for date, day in combined.groupby("Date"):

        weights = build_daily_portfolio(day)

        current_weights = weights.to_dict()

        tickers = (
            set(previous_weights) |
            set(current_weights)
        )

        turnover = sum(
            abs(
                current_weights.get(ticker, 0)
                - previous_weights.get(ticker, 0)
            )
            for ticker in tickers
        )

        cost = turnover * TRANSACTION_COST

        returns = day.set_index(
            "Ticker"
        )["Next_Return"]

        gross_return = sum(
            weight * returns.get(ticker, 0)
            for ticker, weight in current_weights.items()
        )

        net_return = gross_return - cost

        previous_equity = equity

        equity *= (1 + net_return)

        history.append({

            "Date": date,

            "Equity": equity,

            "Daily_PnL": equity - previous_equity,

            "Return": net_return,

            "Positions": len(current_weights),

            "Cash_Weight": max(
                0,
                1 - sum(current_weights.values())
            ),

            "Turnover": turnover,

            "Transaction_Cost": cost

        })

        previous_weights = current_weights

    return pd.DataFrame(history)
