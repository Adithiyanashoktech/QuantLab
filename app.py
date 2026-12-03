
# ==========================================================
# ASTRAQUANT AI VERSION 2
# MULTI-ASSET MACHINE LEARNING RESEARCH DASHBOARD
# ==========================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

from config import (
    PROJECT_NAME,
    ASSETS,
    INITIAL_CAPITAL,
    DEFAULT_PROFIT_GOAL,
    DEFAULT_GOAL_PERIOD,
    CONFIDENCE_THRESHOLD,
    MAX_ASSET_WEIGHT
)

from data_engine import (
    download_asset,
    download_live_prices,
    download_multiple_assets
)

from indicators import calculate_indicators

from ml_engine import (
    train_models,
    ensemble_predictions,
    predict_latest_probability
)

from backtester import run_backtest

from paper_trader import PaperTradingAccount
from portfolio import generate_portfolio_weights

from analytics import (
    calculate_performance,
    track_profit_goal,
    weekly_progress_tracker,
    calculate_risk
)


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title=PROJECT_NAME,
    page_icon="📈",
    layout="wide"
)


@st.cache_data(ttl="1h", max_entries=4)
def load_paper_training_data(tickers):

    return {
        ticker: data
        for ticker in tickers
        if (data := download_asset(ticker)) is not None
    }


@st.cache_data(ttl="1h", max_entries=4)
def calculate_paper_signals(tickers):

    historical_data = load_paper_training_data(tickers)
    probabilities = {}
    errors = {}

    for ticker in tickers:

        raw_data = historical_data.get(ticker)

        if raw_data is None:
            errors[ticker] = "Historical training data is unavailable."
            continue

        try:
            index = pd.DatetimeIndex(raw_data.index)
            market_date = pd.Timestamp.now(
                tz=index.tz or "UTC"
            ).date()

            if not index.empty and index[-1].date() == market_date:
                raw_data = raw_data.iloc[:-1]

            features = calculate_indicators(
                raw_data,
                include_unlabeled=True
            )
            probability = predict_latest_probability(features)
        except Exception as error:
            errors[ticker] = f"Model signal failed: {error}"
            continue

        if probability is None:
            errors[ticker] = (
                "Not enough valid completed daily history for a model signal."
            )
            continue

        probabilities[ticker] = probability

    return probabilities, errors


# ==========================================================
# 2. SESSION STATE
# ==========================================================

if "history" not in st.session_state:
    st.session_state.history = None

if "metrics" not in st.session_state:
    st.session_state.metrics = None

if "model_reports" not in st.session_state:
    st.session_state.model_reports = None

if "goals" not in st.session_state:
    st.session_state.goals = None

if "risk" not in st.session_state:
    st.session_state.risk = None

if "paper_account" not in st.session_state:
    st.session_state.paper_account = None

if "paper_cycle_errors" not in st.session_state:
    st.session_state.paper_cycle_errors = []

if "paper_signal_rows" not in st.session_state:
    st.session_state.paper_signal_rows = []


# ==========================================================
# 3. HEADER
# ==========================================================

st.title("📈 ASTRAQUANT AI")

st.subheader(
    "Multi-Asset Quantitative Research Platform"
)

st.caption(
    "Machine Learning | Backtesting | "
    "Portfolio Analytics | Paper Trading"
)

st.warning(
    "Educational simulation only. "
    "All portfolio balances are virtual. "
    "Profit targets are measurements, not guarantees."
)

st.divider()


# ==========================================================
# 4. SIDEBAR CONFIGURATION
# ==========================================================

st.sidebar.title("⚙️ System Configuration")

st.sidebar.caption("Portfolio Settings")

capital = st.sidebar.number_input(
    "Starting Virtual Capital ($)",
    min_value=100.0,
    value=float(INITIAL_CAPITAL),
    step=500.0
)

goal = st.sidebar.number_input(
    "Profit Tracking Target ($)",
    min_value=0.0,
    value=float(DEFAULT_PROFIT_GOAL),
    step=25.0
)

goal_period = st.sidebar.selectbox(
    "Goal Period",
    ["Daily", "Weekly", "Monthly"],
    index=[
        "Daily",
        "Weekly",
        "Monthly"
    ].index(DEFAULT_GOAL_PERIOD)
)


# ==========================================================
# 5. ASSET SELECTION
# ==========================================================

st.sidebar.divider()

st.sidebar.subheader("Market Selection")

available_assets = [
    ticker
    for tickers in ASSETS.values()
    for ticker in tickers
]

selected_assets = st.sidebar.multiselect(
    "Select Assets",
    available_assets,
    default=available_assets
)


# ==========================================================
# 6. RESEARCH BUTTON
# ==========================================================

st.sidebar.divider()

run_button = st.sidebar.button(
    "🚀 Run AI Research",
    use_container_width=True
)


# ==========================================================
# 7. MAIN RESEARCH ENGINE
# ==========================================================

def execute_research():

    if not selected_assets:

        st.error("Select at least one asset.")

        return

    selected_categories = {

        category: [
            ticker
            for ticker in tickers
            if ticker in selected_assets
        ]

        for category, tickers in ASSETS.items()

    }

    selected_categories = {

        category: tickers

        for category, tickers in selected_categories.items()

        if tickers

    }

    progress = st.progress(0)

    status = st.empty()

    # ------------------------------------------------------
    # DOWNLOAD MARKET DATA
    # ------------------------------------------------------

    status.write(
        "Downloading historical market data..."
    )

    market_data = download_multiple_assets(
        selected_categories
    )

    progress.progress(15)

    if not market_data:

        st.error(
            "No historical market data was downloaded."
        )

        return

    predictions = []

    model_reports = []

    total = len(market_data)

    # ------------------------------------------------------
    # TRAIN MACHINE LEARNING MODELS
    # ------------------------------------------------------

    for number, (ticker, raw_data) in enumerate(
        market_data.items()
    ):

        status.write(
            f"Training AI models: {ticker}"
        )

        featured_data = calculate_indicators(
            raw_data
        )

        trained = train_models(
            featured_data
        )

        if trained is None:
            continue

        output = ensemble_predictions(
            trained
        )

        if output is None:
            continue

        output = output.copy()

        output = output.reset_index()

        output.rename(
            columns={
                output.columns[0]: "Date"
            },
            inplace=True
        )

        output["Ticker"] = ticker

        predictions.append(output)

        # Save model comparison results.
        for report in trained["predictions"]:

            model_reports.append({

                "Ticker": ticker,

                "Model": report["Model"],

                "Accuracy": report["Accuracy"],

                "Precision": report["Precision"]

            })

        progress.progress(
            15 + int(
                60 * (number + 1) / total
            )
        )

    if not predictions:

        st.error(
            "No assets produced valid predictions."
        )

        return

    # ------------------------------------------------------
    # HISTORICAL BACKTESTING
    # ------------------------------------------------------

    status.write(
        "Running historical portfolio simulation..."
    )

    history = run_backtest(predictions)

    if history.empty:

        st.error(
            "The backtest did not produce results."
        )

        return

    # Adjust the simulated portfolio to selected capital.
    # The original backtester uses INITIAL_CAPITAL.
    scale = capital / INITIAL_CAPITAL

    history["Equity"] *= scale

    history["Daily_PnL"] *= scale

    history["Transaction_Cost"] *= scale

    progress.progress(85)

    # ------------------------------------------------------
    # PAPER ACCOUNT
    # ------------------------------------------------------

    account = PaperTradingAccount(capital)

    account.update_from_backtest(history)

    # ------------------------------------------------------
    # ANALYTICS
    # ------------------------------------------------------

    metrics = calculate_performance(history)

    goals = track_profit_goal(
        history,
        target=goal,
        period=goal_period
    )

    weekly_report = weekly_progress_tracker(
        history,
        target=goal
    )

    risk = calculate_risk(history)

    # ------------------------------------------------------
    # SAVE REPORTS
    # ------------------------------------------------------

    os.makedirs("reports", exist_ok=True)

    history.to_csv(
        "reports/backtest_history.csv",
        index=False
    )

    goals.to_csv(
        "reports/profit_goal_report.csv"
    )

    weekly_report.to_csv(
        "reports/weekly_progress_report.csv",
        index=False
    )

    pd.DataFrame(model_reports).to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    # ------------------------------------------------------
    # STORE RESULTS
    # ------------------------------------------------------

    st.session_state.history = history

    st.session_state.metrics = metrics

    st.session_state.model_reports = model_reports

    st.session_state.goals = goals

    st.session_state.weekly_report = weekly_report

    st.session_state.risk = risk

    st.session_state.capital = capital

    progress.progress(100)

    status.success(
        "AstraQuant research simulation completed!"
    )


# ==========================================================
# 8. EXECUTE RESEARCH
# ==========================================================

if run_button:

    with st.spinner(
        "AstraQuant AI is analyzing historical data..."
    ):

        execute_research()


# ==========================================================
# 8A. LIVE-PRICE PAPER TRADING
# ==========================================================

st.divider()
st.header("Automated paper trading")
st.warning(
    "Simulation only: this bot does not connect to a broker or place real orders. "
    "Intraday quotes from Yahoo Finance may be delayed or unavailable. "
    "The account is kept in this browser session and may reset when the session ends."
)

paper_auto_run = st.toggle(
    "Automatically run a paper-trading cycle every 15 minutes while this page is open",
    key="paper_auto_run"
)


@st.fragment(run_every="15m" if paper_auto_run else None)
def render_paper_trading():

    account = st.session_state.paper_account

    run_cycle = st.button(
        "Run paper bot cycle now",
        type="primary"
    )

    if paper_auto_run or run_cycle:

        if account is None:
            account = PaperTradingAccount(capital)
            st.session_state.paper_account = account

        if not selected_assets:
            st.error("Select at least one asset in the sidebar.")
        else:
            with st.spinner(
                "Refreshing intraday prices and calculating model signals..."
            ):
                selected_tickers = tuple(selected_assets)
                probabilities, signal_errors = calculate_paper_signals(
                    selected_tickers
                )
                quotes, quote_errors = download_live_prices(
                    selected_tickers
                )

                cycle_errors = {
                    ticker: message
                    for ticker, message in quote_errors.items()
                }
                cycle_errors.update(signal_errors)

                managed_tickers = [
                    ticker
                    for ticker in probabilities
                    if ticker in quotes
                ]

                weights = generate_portfolio_weights(
                    pd.Series(probabilities)
                )

                if quotes:
                    account.update_prices(quotes)

                if managed_tickers:
                    trades = account.rebalance(
                        weights.to_dict(),
                        quotes,
                        managed_tickers
                    )
                    st.session_state.paper_signal_rows = [
                        {
                            "Ticker": ticker,
                            "Probability": probability,
                            "Target Weight": float(weights.get(ticker, 0.0)),
                            "Model Signal": (
                                "Buy"
                                if probability >= CONFIDENCE_THRESHOLD
                                else "Hold cash / exit"
                            ),
                            "Quote": quotes[ticker]["price"],
                            "Quote Time": pd.Timestamp(
                                quotes[ticker]["timestamp"]
                            )
                        }
                        for ticker, probability in probabilities.items()
                        if ticker in quotes
                    ]
                    account.balance = account.equity()
                    st.success(
                        f"Paper cycle complete. Simulated orders: {len(trades)}."
                    )
                elif not quotes:
                    st.error(
                        "No intraday prices were available; no simulated orders were placed."
                    )
                else:
                    account.rebalance({}, quotes, [])
                    st.warning(
                        "No complete model-and-price signals were available; "
                        "no simulated orders were placed."
                    )

                st.session_state.paper_cycle_errors = [
                    f"{ticker}: {message}"
                    for ticker, message in cycle_errors.items()
                ]

    account = st.session_state.paper_account

    if account is None:
        st.info(
            "Choose your virtual starting capital in the sidebar, then run a paper bot cycle."
        )
        return

    if st.session_state.paper_cycle_errors:
        st.warning(
            "Some selected assets were skipped this cycle:\n\n"
            + "\n".join(
                f"- {message}"
                for message in st.session_state.paper_cycle_errors
            )
        )

    summary = account.account_summary()

    with st.container(horizontal=True):
        st.metric(
            "Virtual equity",
            f"${summary['Current Virtual Balance']:,.2f}",
            border=True
        )
        st.metric(
            "Total simulated P&L",
            f"${summary['Total P&L']:,.2f}",
            delta=f"{summary['Return Percentage']:.2f}% return",
            border=True
        )
        st.metric(
            "Available cash",
            f"${summary['Cash']:,.2f}",
            border=True
        )
        st.metric(
            "Unrealized P&L",
            f"${summary['Unrealized P&L']:,.2f}",
            border=True
        )

    st.caption(
        f"Starting virtual capital: ${summary['Starting Balance']:,.2f} · "
        f"Realized P&L: ${summary['Realized P&L']:,.2f} · "
        f"Maximum target per asset: {MAX_ASSET_WEIGHT:.0%}. "
        "Signals use daily history; simulated fills use the latest available intraday quote."
    )

    if account.equity_history:
        equity_history = pd.DataFrame(account.equity_history)
        st.line_chart(
            equity_history,
            x="Timestamp",
            y="Equity",
            alt="Virtual account equity recorded after each paper-trading cycle"
        )

    position_rows = [
        {
            "Ticker": ticker,
            "Quantity": position["quantity"],
            "Average Cost": position["average_cost"],
            "Latest Price": account.last_prices.get(
                ticker,
                position["average_cost"]
            ),
            "Market Value": (
                position["quantity"]
                * account.last_prices.get(
                    ticker,
                    position["average_cost"]
                )
            ),
            "Unrealized P&L": (
                position["quantity"]
                * (
                    account.last_prices.get(
                        ticker,
                        position["average_cost"]
                    )
                    - position["average_cost"]
                )
            )
        }
        for ticker, position in account.positions.items()
    ]

    st.subheader("Open simulated positions")

    if position_rows:
        st.dataframe(
            pd.DataFrame(position_rows),
            hide_index=True,
            alt="Open paper-trading positions, quantities, market values, and unrealized profit or loss",
            column_config={
                "Average Cost": st.column_config.NumberColumn(format="$%.2f"),
                "Latest Price": st.column_config.NumberColumn(format="$%.2f"),
                "Market Value": st.column_config.NumberColumn(format="$%.2f"),
                "Unrealized P&L": st.column_config.NumberColumn(format="$%.2f")
            }
        )
    else:
        st.caption("No open simulated positions.")

    if st.session_state.paper_signal_rows:
        st.subheader("Latest model signals")
        st.dataframe(
            pd.DataFrame(st.session_state.paper_signal_rows),
            hide_index=True,
            alt="Most recent model probabilities, target allocations, and intraday prices",
            column_config={
                "Probability": st.column_config.NumberColumn(
                    format="percent"
                ),
                "Target Weight": st.column_config.NumberColumn(
                    format="percent"
                ),
                "Quote": st.column_config.NumberColumn(format="$%.2f"),
                "Quote Time": st.column_config.DatetimeColumn(
                    "Quote time"
                )
            }
        )

    if account.transactions:
        st.subheader("Recent simulated trades")
        st.dataframe(
            pd.DataFrame(account.transactions[-20:]).iloc[::-1],
            hide_index=True,
            alt="Most recent simulated buys and sells with prices, fees, and realized profit or loss",
            column_config={
                "Quantity": st.column_config.NumberColumn(format="%.6f"),
                "Price": st.column_config.NumberColumn(format="$%.2f"),
                "Notional": st.column_config.NumberColumn(format="$%.2f"),
                "Fee": st.column_config.NumberColumn(format="$%.2f"),
                "Realized P&L": st.column_config.NumberColumn(format="$%.2f")
            }
        )


render_paper_trading()


# ==========================================================
# 9. HISTORICAL DASHBOARD RESULTS
# ==========================================================

if st.session_state.history is not None:

    history = st.session_state.history

    metrics = st.session_state.metrics

    goals = st.session_state.goals

    weekly_report = st.session_state.weekly_report

    risk = st.session_state.risk

    capital = st.session_state.capital

    latest_balance = history["Equity"].iloc[-1]

    total_profit = latest_balance - capital

    st.divider()

    # ======================================================
    # PORTFOLIO OVERVIEW
    # ======================================================

    st.header("💰 Virtual Portfolio Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Starting Capital",
        f"${capital:,.2f}"
    )

    c2.metric(
        "Current Virtual Equity",
        f"${latest_balance:,.2f}"
    )

    c3.metric(
        "Simulated P&L",
        f"${total_profit:,.2f}"
    )

    c4.metric(
        "Total Return",
        f"{metrics['Total Return']:.2f}%"
    )

    # ======================================================
    # PORTFOLIO PERFORMANCE
    # ======================================================

    st.divider()

    st.header("📊 Portfolio Performance")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        history["Date"],
        history["Equity"],
        label="Virtual Portfolio"
    )

    ax.axhline(
        capital,
        linestyle="--",
        label="Starting Capital"
    )

    ax.set_title(
        "AstraQuant AI Portfolio Equity"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel("Virtual Portfolio Value ($)")

    ax.legend()

    ax.grid(True)

    st.pyplot(fig)

    plt.close(fig)

    # ======================================================
    # PROFIT GOAL TRACKER
    # ======================================================

    st.divider()

    st.header("🎯 Profit Goal Tracker")

    st.caption(
        f"Tracking ${goal:,.2f} per {goal_period.lower()} "
        "in the historical simulation."
    )

    st.dataframe(
        goals.tail(30),
        use_container_width=True
    )

    # ======================================================
    # WEEKLY CUMULATIVE PROFIT TRACKER
    # ======================================================

    st.divider()

    st.header(
        "📅 Weekly Profit Goal Progress"
    )

    st.caption(
        f"Weekly cumulative progress toward ${goal:,.2f}."
    )

    if not weekly_report.empty:

        # Latest available week.
        latest_week = (
            pd.to_datetime(
                weekly_report["Date"]
            ).max().to_period("W")
        )

        current_week = weekly_report[
            pd.to_datetime(
                weekly_report["Date"]
            ).dt.to_period("W") == latest_week
        ]

        current_progress = (
            current_week["Weekly_Cumulative_PnL"].iloc[-1]
        )

        progress_value = min(
            max(current_progress / goal, 0.0),
            1.0
        ) if goal > 0 else 0.0

        st.metric(
            "Latest Week Cumulative P&L",
            f"${current_progress:,.2f}",
            delta=f"${current_progress - goal:,.2f} vs target"
        )

        st.progress(progress_value)

        st.dataframe(
            current_week.drop(
                columns=["Week"]
            ),
            use_container_width=True
        )

        with st.expander(
            "View all historical weekly progress"
        ):

            st.dataframe(
                weekly_report,
                use_container_width=True
            )

    # ======================================================
    # MACHINE LEARNING COMPARISON
    # ======================================================

    st.divider()

    st.header(
        "🧠 Machine Learning Model Comparison"
    )

    model_df = pd.DataFrame(
        st.session_state.model_reports
    )

    if not model_df.empty:

        model_display = model_df.copy()

        model_display["Accuracy"] = (
            model_display["Accuracy"] * 100
        ).round(2)

        model_display["Precision"] = (
            model_display["Precision"] * 100
        ).round(2)

        st.dataframe(
            model_display,
            use_container_width=True
        )

    # ======================================================
    # RISK ANALYTICS
    # ======================================================

    st.divider()

    st.header("⚠️ Risk Analytics")

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Maximum Drawdown",
        f"{metrics['Maximum Drawdown']:.2f}%"
    )

    r2.metric(
        "Annualized Volatility",
        f"{metrics['Annualized Volatility']:.2f}%"
    )

    r3.metric(
        "Sharpe Ratio",
        f"{metrics['Sharpe Ratio']:.2f}"
    )

    r4, r5, r6 = st.columns(3)

    r4.metric(
        "Best Simulated Day",
        f"${risk['Best Day']:,.2f}"
    )

    r5.metric(
        "Worst Simulated Day",
        f"${risk['Worst Day']:,.2f}"
    )

    r6.metric(
        "Trading Days Tested",
        risk["Total Trading Days"]
    )

    # ======================================================
    # HISTORICAL RECORDS
    # ======================================================

    st.divider()

    st.header(
        "📋 Historical Simulation Records"
    )

    st.dataframe(
        history.tail(30),
        use_container_width=True
    )

    # ======================================================
    # DOWNLOAD REPORTS
    # ======================================================

    st.divider()

    st.header("📥 Download Research Reports")

    d1, d2, d3 = st.columns(3)

    d1.download_button(
        "Download Backtest CSV",
        data=history.to_csv(index=False),
        file_name="astraquant_backtest.csv",
        mime="text/csv"
    )

    d2.download_button(
        "Download Goal Report",
        data=goals.to_csv(),
        file_name="astraquant_goals.csv",
        mime="text/csv"
    )

    d3.download_button(
        "Download Weekly Report",
        data=weekly_report.to_csv(index=False),
        file_name="astraquant_weekly.csv",
        mime="text/csv"
    )


# ==========================================================
# 10. INITIAL DASHBOARD
# ==========================================================

else:

    st.info(
        "Select your assets and configure your virtual "
        "capital and profit target in the sidebar. "
        "Then click Run AI Research."
    )

    st.header("🌎 Supported Asset Categories")

    for category, tickers in ASSETS.items():

        with st.expander(category):

            st.write(", ".join(tickers))


# ==========================================================
# 11. FOOTER
# ==========================================================

st.divider()

st.caption(
    "ASTRAQUANT AI v2.0 | Quantitative Research "
    "| Historical Backtesting | Paper Trading"
)
