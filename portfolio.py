
import pandas as pd

from config import (
    CONFIDENCE_THRESHOLD,
    MAX_ASSET_WEIGHT
)


def generate_portfolio_weights(
    probabilities,
    confidence_threshold=CONFIDENCE_THRESHOLD
):

    eligible = probabilities[
        probabilities >= confidence_threshold
    ].copy()

    if eligible.empty:
        return pd.Series(dtype=float)

    # Higher confidence receives a larger relative allocation.
    scores = eligible - confidence_threshold

    if scores.sum() <= 0:
        return pd.Series(dtype=float)

    weights = scores / scores.sum()

    # Apply a maximum asset allocation.
    weights = weights.clip(
        upper=MAX_ASSET_WEIGHT
    )

    if weights.sum() <= 0:
        return pd.Series(dtype=float)

    # Unallocated capital remains in virtual cash.
    return weights


def build_daily_portfolio(day):

    probabilities = day.set_index(
        "Ticker"
    )["Probability"]

    return generate_portfolio_weights(
        probabilities
    )
