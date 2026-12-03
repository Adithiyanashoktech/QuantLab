
from datetime import datetime, timezone

from config import TRANSACTION_COST


class PaperTradingAccount:

    def __init__(self, starting_balance=10000):

        self.starting_balance = float(
            starting_balance
        )

        self.balance = float(
            starting_balance
        )

        self.cash = float(starting_balance)

        self.positions = {}

        self.transactions = []

        self.last_prices = {}

        self.equity_history = []

        self.realized_pnl = 0.0

    def update_from_backtest(self, history):

        if history.empty:
            return

        self.balance = float(
            history["Equity"].iloc[-1]
        )

        self.cash = self.balance

        self.positions = {}

    def update_prices(self, prices):

        for ticker, quote in prices.items():
            self.last_prices[ticker] = float(quote["price"])

    def market_value(self):

        return sum(
            position["quantity"] * self.last_prices.get(ticker, 0.0)
            for ticker, position in self.positions.items()
        )

    def unrealized_pnl(self):

        return sum(
            position["quantity"]
            * (
                self.last_prices.get(ticker, position["average_cost"])
                - position["average_cost"]
            )
            for ticker, position in self.positions.items()
        )

    def equity(self):

        return self.cash + self.market_value()

    def rebalance(self, target_weights, prices, managed_tickers):

        self.update_prices(prices)
        starting_equity = self.equity()
        timestamp = datetime.now(timezone.utc).isoformat()
        cycle_trades = []

        targets = {
            ticker: starting_equity * float(target_weights.get(ticker, 0.0))
            for ticker in managed_tickers
            if ticker in prices
        }

        # Sell first so proceeds can fund buys in the same paper cycle.
        for ticker, target_value in targets.items():

            price = self.last_prices[ticker]
            position = self.positions.get(
                ticker,
                {"quantity": 0.0, "average_cost": 0.0}
            )
            current_value = position["quantity"] * price
            difference = target_value - current_value

            if difference >= -5.0 or position["quantity"] <= 0:
                continue

            quantity = min(
                position["quantity"],
                -difference / price
            )
            notional = quantity * price
            fee = notional * TRANSACTION_COST
            realized = (
                quantity * (price - position["average_cost"])
                - fee
            )

            self.cash += notional - fee
            self.realized_pnl += realized
            remaining = position["quantity"] - quantity

            if remaining <= 1e-10:
                self.positions.pop(ticker, None)
            else:
                position["quantity"] = remaining
                self.positions[ticker] = position

            cycle_trades.append(
                self._record_trade(
                    timestamp,
                    ticker,
                    "SELL",
                    quantity,
                    price,
                    notional,
                    fee,
                    realized
                )
            )

        for ticker, target_value in targets.items():

            price = self.last_prices[ticker]
            position = self.positions.get(
                ticker,
                {"quantity": 0.0, "average_cost": 0.0}
            )
            current_value = position["quantity"] * price
            difference = target_value - current_value

            if difference <= 5.0:
                continue

            quantity = min(
                difference / (price * (1 + TRANSACTION_COST)),
                self.cash / (price * (1 + TRANSACTION_COST))
            )

            if quantity <= 0:
                continue

            notional = quantity * price
            fee = notional * TRANSACTION_COST
            new_quantity = position["quantity"] + quantity
            total_cost = (
                position["quantity"] * position["average_cost"]
                + notional
                + fee
            )

            self.cash -= notional + fee
            self.positions[ticker] = {
                "quantity": new_quantity,
                "average_cost": total_cost / new_quantity
            }

            cycle_trades.append(
                self._record_trade(
                    timestamp,
                    ticker,
                    "BUY",
                    quantity,
                    price,
                    notional,
                    fee,
                    0.0
                )
            )

        self.balance = self.equity()
        self.equity_history.append(
            {
                "Timestamp": timestamp,
                "Equity": self.balance,
                "Cash": self.cash,
                "Total P&L": self.get_profit_loss()
            }
        )

        return cycle_trades

    def _record_trade(
        self,
        timestamp,
        ticker,
        side,
        quantity,
        price,
        notional,
        fee,
        realized_pnl
    ):

        trade = {
            "Timestamp": timestamp,
            "Ticker": ticker,
            "Side": side,
            "Quantity": quantity,
            "Price": price,
            "Notional": notional,
            "Fee": fee,
            "Realized P&L": realized_pnl
        }

        self.transactions.append(trade)
        return trade

    def get_profit_loss(self):

        return (
            self.equity() -
            self.starting_balance
        )

    def get_return_percentage(self):

        if self.starting_balance == 0:
            return 0

        return (
            self.get_profit_loss() /
            self.starting_balance
        ) * 100

    def account_summary(self):

        return {

            "Starting Balance": self.starting_balance,

            "Current Virtual Balance": self.equity(),

            "Total P&L": self.get_profit_loss(),

            "Return Percentage": self.get_return_percentage(),

            "Cash": self.cash,

            "Market Value": self.market_value(),

            "Unrealized P&L": self.unrealized_pnl(),

            "Realized P&L": self.realized_pnl

        }
