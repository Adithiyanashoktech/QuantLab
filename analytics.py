
# ==========================================================
# ASTRAQUANT AI - ANALYTICS ENGINE
# ==========================================================

import pandas as pd
import numpy as np


# ----------------------------------------------------------
# 1. GENERAL PERFORMANCE ANALYSIS
# ----------------------------------------------------------

def calculate_performance(history):

    if history.empty:
        return {}

    returns = history["Return"]
    equity = history["Equity"]

    total_profit = (
        equity.iloc[-1] - equity.iloc[0]
    )

    total_return = (
        equity.iloc[-1] / equity.iloc[0] - 1
    ) * 100

    running_max = equity.cummax()

    drawdown = (
        equity / running_max - 1
    )

    max_drawdown = drawdown.min() * 100

    volatility = (
        returns.std() * np.sqrt(252) * 100
        if len(returns) > 1 else 0
    )

    sharpe = (
        returns.mean() / returns.std()
        * np.sqrt(252)
        if len(returns) > 1 and returns.std() > 0
        else 0
    )

    return {
        "Total Profit": total_profit,
        "Total Return": total_return,
        "Maximum Drawdown": max_drawdown,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe
    }


# ----------------------------------------------------------
# 2. DAILY / WEEKLY / MONTHLY GOAL TRACKER
# ----------------------------------------------------------

def track_profit_goal(
    history,
    target=200,
    period="Daily"
):

    df = history.copy()

    if df.empty:
        return pd.DataFrame()

    df["Date"] = pd.to_datetime(df["Date"])

    if period == "Daily":

        df["Period"] = df["Date"].dt.date

    elif period == "Weekly":

        df["Period"] = df["Date"].dt.to_period("W")

    elif period == "Monthly":

        df["Period"] = df["Date"].dt.to_period("M")

    else:

        raise ValueError(
            "Choose Daily, Weekly or Monthly."
        )

    goals = df.groupby("Period").agg(
        Simulated_Profit=("Daily_PnL", "sum"),
        Final_Equity=("Equity", "last")
    )

    goals["Target"] = target

    goals["Difference"] = (
        goals["Simulated_Profit"] - target
    )

    goals["Status"] = np.where(
        goals["Simulated_Profit"] >= target,
        "Target reached in simulation",
        "Target not reached"
    )

    return goals


# ----------------------------------------------------------
# 3. WEEKLY CUMULATIVE PROFIT TRACKER
# ----------------------------------------------------------

def weekly_progress_tracker(
    history,
    target=200
):

    df = history.copy()

    if df.empty:
        return pd.DataFrame()

    df["Date"] = pd.to_datetime(df["Date"])

    # Aggregate daily profit if multiple records exist.
    daily = df.groupby(
        "Date",
        as_index=False
    ).agg(
        Daily_PnL=("Daily_PnL", "sum")
    )

    daily["Week"] = daily["Date"].dt.to_period("W")

    daily["Day"] = daily["Date"].dt.day_name()

    # Running cumulative weekly P&L.
    daily["Weekly_Cumulative_PnL"] = (
        daily.groupby("Week")["Daily_PnL"].cumsum()
    )

    daily["Target"] = target

    daily["Remaining"] = (
        target - daily["Weekly_Cumulative_PnL"]
    ).clip(lower=0)

    daily["Status"] = np.where(
        daily["Weekly_Cumulative_PnL"] >= target,
        "Target reached",
        "In progress"
    )

    return daily[
        [
            "Date",
            "Day",
            "Daily_PnL",
            "Weekly_Cumulative_PnL",
            "Target",
            "Remaining",
            "Status"
        ]
    ]


# ----------------------------------------------------------
# 4. RISK ANALYSIS
# ----------------------------------------------------------

def calculate_risk(history):

    if history.empty:
        return {}

    returns = history["Return"]

    return {
        "Best Day": history["Daily_PnL"].max(),
        "Worst Day": history["Daily_PnL"].min(),
        "Positive Days": int(
            (history["Daily_PnL"] > 0).sum()
        ),
        "Negative Days": int(
            (history["Daily_PnL"] < 0).sum()
        ),
        "Total Trading Days": len(history)
    }


