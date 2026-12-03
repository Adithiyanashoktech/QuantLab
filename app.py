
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
    DEFAULT_GOAL_PERIOD
)

from data_engine import download_multiple_assets

from indicators import calculate_indicators

from ml_engine import (
    train_models,
    ensemble_predictions
)

from backtester import run_backtest

from paper_trader import PaperTradingAccount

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
# 9. DASHBOARD RESULTS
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

