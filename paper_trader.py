
import pandas as pd


class PaperTradingAccount:

    def __init__(self, starting_balance=10000):

        self.starting_balance = float(
            starting_balance
        )

        self.balance = float(
            starting_balance
        )

        self.positions = {}

        self.transactions = []

    def update_from_backtest(self, history):

        if history.empty:
            return

        self.balance = float(
            history["Equity"].iloc[-1]
        )

    def get_profit_loss(self):

        return (
            self.balance -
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

            "Current Virtual Balance": self.balance,

            "Total P&L": self.get_profit_loss(),

            "Return Percentage": self.get_return_percentage()

        }
