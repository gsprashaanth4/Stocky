class Portfolio:
    def __init__(self, initial_capital):
        self.cash = float(initial_capital)
        self.shares = 0.0
        self.dividend_receivable = 0.0

    def get_equity(self, price):
        position_value = self.shares * price

        return (
            self.cash
            + position_value
            + self.dividend_receivable
        )

    def get_allocation(self, price):
        equity = self.get_equity(price)

        if equity <= 0:
            return 0.0

        return (self.shares * price) / equity

    def get_cash_ratio(self, price):
        equity = self.get_equity(price)

        if equity <= 0:
            return 0.0

        return self.cash / equity

    def get_info(self, price):
        position_value = self.shares * price
        equity = self.get_equity(price)

        return {
            "cash": self.cash,
            "shares": self.shares,
            "position_value": position_value,
            "dividend_receivable": self.dividend_receivable,
            "equity": equity,
            "allocation": self.get_allocation(price),
            "cash_ratio": self.get_cash_ratio(price)
        }

    def rebalance(self, target_allocation, price, fee_rate=0.001):
        if not 0.0 <= target_allocation <= 1.0:
            raise ValueError("Invalid target allocation")

        if price <= 0:
            raise ValueError("Price must be positive")

        equity_before = self.get_equity(price)

        target_position_value = equity_before * target_allocation
        current_position_value = self.shares * price

        trade_value = target_position_value - current_position_value

        # BUY
        if trade_value > 0:
            # Account for transaction fees when determining purchase quantity
            desired_quantity = trade_value / (price * (1.0 + fee_rate))
            affordable_quantity = self.cash / (price * (1.0 + fee_rate))
            quantity = min(desired_quantity, affordable_quantity)

            cost = quantity * price
            fee = cost * fee_rate

            self.cash -= cost + fee
            self.shares += quantity

            trade_type = "BUY"

        # SELL
        elif trade_value < 0:
            quantity = min(-trade_value / price, self.shares)

            proceeds = quantity * price
            fee = proceeds * fee_rate

            self.cash += proceeds - fee
            self.shares -= quantity

            trade_type = "SELL"

        else:
            quantity = 0.0
            fee = 0.0
            trade_type = "HOLD"

        return {
            "type": trade_type,
            "quantity": quantity,
            "fee": fee,
            "equity_after": self.get_equity(price),
            "allocation_after": self.get_allocation(price)
        }

    def receive_dividend(self, dividend_per_share):
        if dividend_per_share < 0:
            raise ValueError("Dividend cannot be negative")

        dividend = self.shares * dividend_per_share
        self.dividend_receivable += dividend

        return {
            "shares_eligible": self.shares,
            "dividend_per_share": dividend_per_share,
            "dividend_received": dividend,
            "total_receivable": self.dividend_receivable
        }