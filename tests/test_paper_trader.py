import unittest

from paper_trader import PaperTradingAccount


class PaperTradingAccountTests(unittest.TestCase):

    def test_buy_respects_target_and_records_fee(self):

        account = PaperTradingAccount(1000)
        quotes = {"AAA": {"price": 10.0, "timestamp": "2026-01-01T10:00:00"}}

        trades = account.rebalance(
            {"AAA": 0.5},
            quotes,
            ["AAA"]
        )

        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["Side"], "BUY")
        self.assertGreater(account.positions["AAA"]["quantity"], 0)
        self.assertLess(account.cash, 1000)
        self.assertLess(account.equity(), 1000)

    def test_zero_target_sells_position_and_tracks_realized_pnl(self):

        account = PaperTradingAccount(1000)
        account.rebalance(
            {"AAA": 0.5},
            {"AAA": {"price": 10.0, "timestamp": "2026-01-01T10:00:00"}},
            ["AAA"]
        )

        trades = account.rebalance(
            {},
            {"AAA": {"price": 12.0, "timestamp": "2026-01-02T10:00:00"}},
            ["AAA"]
        )

        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["Side"], "SELL")
        self.assertNotIn("AAA", account.positions)
        self.assertGreater(account.realized_pnl, 0)
        self.assertGreater(account.get_profit_loss(), 0)

    def test_small_target_does_not_create_trade(self):

        account = PaperTradingAccount(1000)
        trades = account.rebalance(
            {"AAA": 0.001},
            {"AAA": {"price": 10.0, "timestamp": "2026-01-01T10:00:00"}},
            ["AAA"]
        )

        self.assertEqual(trades, [])
        self.assertEqual(account.cash, 1000)
        self.assertEqual(account.positions, {})


if __name__ == "__main__":
    unittest.main()
