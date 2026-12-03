
# ASTRAQUANT AI CONFIGURATION

PROJECT_NAME = "AstraQuant AI"
VERSION = "2.0"

INITIAL_CAPITAL = 10000.00

DEFAULT_PROFIT_GOAL = 200.00
DEFAULT_GOAL_PERIOD = "Daily"

CONFIDENCE_THRESHOLD = 0.55

TRANSACTION_COST = 0.001
MAX_ASSET_WEIGHT = 0.20

TRAINING_RATIO = 0.70
HISTORICAL_PERIOD = "5y"

ASSETS = {
    "Stocks": [
        "AAPL",
        "MSFT",
        "NVDA",
        "GOOGL",
        "AMZN"
    ],

    "Crypto": [
        "BTC-USD",
        "ETH-USD"
    ],

    "Forex": [
        "EURUSD=X",
        "GBPUSD=X"
    ],

    "Bonds": [
        "BND",
        "TLT",
        "AGG"
    ],

    "Commodities": [
        "GLD",
        "SLV"
    ],

    "ETFs": [
        "SPY",
        "QQQ",
        "VTI"
    ]
}

FEATURES = [
    "Return",
    "SMA_10",
    "SMA_20",
    "SMA_50",
    "Volatility",
    "RSI",
    "Momentum",
    "Volume_Change"
]
