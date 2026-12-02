import numpy as np
import pandas as pd
import yfinance as yf

# specifying the ticker and start date for the yfinance data
TICKER = "AAPL"
START_DATE = "2000-01-01"

# the look back window for the networks in DQN
WINDOW = 20
INITIAL_CAPITAL = 10_000.0 # principle portfolio cash

# dataframe downloaded from yfinance
df = yf.download(
    TICKER,
    start=START_DATE,
    interval="1d",
    auto_adjust=False,
    actions=True,
    repair=False,
    keepna=True,
    prepost=False,
    rounding=False,
    progress=False,
    multi_level_index=False
)

if df is None or df.empty:
    raise RuntimeError(f"N/A for {TICKER}")

df.index.name = "Date"
df = df.reset_index()

required_columns = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Dividends",
    "Stock Splits"
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# making sure chrologically indexed data it is
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates found")

if not df["Date"].is_monotonic_increasing:
    raise ValueError("Dates are not chronological")

raw_df = df.copy(deep=True)

# the features to be computed for the observation
FEATURES = [
    "Return1",
    "Return5",
    "Return20",
    "RPD10",
    "Volatility20",
    "RelativeVolume",
    "RSI14"
]

def calculate_rsi(close, period=14):
    delta = close.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = pd.Series(np.nan, index=close.index)
    avg_loss = pd.Series(np.nan, index=close.index)

    # Initial averages: simple averages of first 14 changes.
    avg_gain.iloc[period] = gains.iloc[1:period + 1].mean()
    avg_loss.iloc[period] = losses.iloc[1:period + 1].mean()

    # Subsequent averages: Wilder smoothing.
    for i in range(period + 1, len(close)):

        avg_gain.iloc[i] = (
            avg_gain.iloc[i - 1] * (period - 1)
            + gains.iloc[i]
        ) / period

        avg_loss.iloc[i] = (
            avg_loss.iloc[i - 1] * (period - 1)
            + losses.iloc[i]
        ) / period

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    rsi.loc[(avg_loss == 0) & (avg_gain > 0)] = 100
    rsi.loc[(avg_loss == 0) & (avg_gain == 0)] = 50

    return rsi

def calculate_features(data):
    result = data.copy()

    price = result["Adj Close"]

    # Price-based features use dividend-and-split-adjusted prices.
    result["Return1"] = price.pct_change(1)
    result["Return5"] = price.pct_change(5)
    result["Return20"] = price.pct_change(20)

    ma10 = price.rolling(10).mean()

    result["RPD10"] = (price - ma10) / ma10

    result["Volatility20"] = (
        result["Return1"].rolling(20).std()
    )

    # Do not include today's volume in its own reference average.
    previous_avg_volume = (
        result["Volume"].rolling(20).mean().shift(1)
    )

    result["RelativeVolume"] = (
        result["Volume"] / previous_avg_volume
    )

    result["RSI14"] = calculate_rsi(price, 14)

    # Remove invalid values.
    result.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Retain only rows with all required features.
    result.dropna(subset=FEATURES, inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result

# dataframe with calculated features
feature_df = calculate_features(raw_df)
TRAIN_END = "2022-01-01"

train_df = feature_df[
    feature_df["Date"] < TRAIN_END
].copy()

test_df = feature_df[
    feature_df["Date"] >= TRAIN_END
].copy()

if train_df.empty or test_df.empty:
    raise RuntimeError("Invalid train/test split")


class FeatureNormalizer:

    def __init__(self, clip_value=5.0):

        self.clip_value = clip_value

        self.mean = None
        self.std = None

    def fit(self, data):

        values = data[FEATURES]

        self.mean = values.mean()
        self.std = values.std(ddof=0)

        # Prevent division by zero.
        self.std = self.std.replace(0, 1.0)

    def transform(self, data):

        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted")

        result = data.copy()

        normalized = (
            result[FEATURES] - self.mean
        ) / self.std

        normalized = normalized.clip(
            -self.clip_value,
            self.clip_value
        )

        result[FEATURES] = normalized

        return result

# building a normalizer instance and fitting it on the training data
normalizer = FeatureNormalizer(clip_value=5.0)
normalizer.fit(train_df)

normalized_train_df = normalizer.transform(train_df)
normalized_test_df = normalizer.transform(test_df)

# concatenating to a normalized dataframe for creation of observation windows
normalized_df = pd.concat(
    [normalized_train_df, normalized_test_df],
    ignore_index=True
)

# ensuring chronologically ordered
normalized_df = normalized_df.sort_values(
    "Date"
).reset_index(drop=True)


def create_observation_windows(data, window=20):

    market_data = data[FEATURES].to_numpy(dtype=np.float32)
    windows = []

    for i in range(window - 1, len(data)):
        observation = market_data[i - window + 1:i + 1]
        windows.append(observation.flatten())

    return np.asarray(windows, dtype=np.float32)


# created a np based observation set
market_observations = create_observation_windows(
    normalized_df,
    WINDOW
)

observation_dates = normalized_df["Date"].iloc[
    WINDOW - 1:
].reset_index(drop=True)

train_mask = observation_dates < TRAIN_END
test_mask = observation_dates >= TRAIN_END

train_observations = market_observations[train_mask.to_numpy()]
test_observations = market_observations[test_mask.to_numpy()]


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

class StockTradingEnv:

    ACTIONS = [0.0, 0.25, 0.50, 0.75, 1.0]

    def __init__(
        self,
        data,
        market_observations,
        initial_capital=10000.0,
        fee_rate=0.001,
        episode_length=252,
        seed=None
    ):

        self.data = data.reset_index(drop=True)

        self.market_observations = np.asarray(
            market_observations,
            dtype=np.float32
        )

        if len(self.data) != len(self.market_observations):
            raise ValueError("Data and observations must have equal lengths")

        self.initial_capital = initial_capital
        self.fee_rate = fee_rate
        self.episode_length = episode_length

        self.rng = np.random.default_rng(seed)

        if episode_length is not None:
            if episode_length <= 0 or episode_length >= len(self.data):
                raise ValueError("Invalid episode length")

        self.index = 0
        self.steps_elapsed = 0

        self.portfolio = None
        self.done = False


    def _get_observation(self):

        row = self.data.iloc[self.index]

        market = self.market_observations[self.index]

        price = float(row["Close"])

        allocation = self.portfolio.get_allocation(price)
        cash_ratio = self.portfolio.get_cash_ratio(price)

        observation = np.concatenate([
            market,
            np.array([allocation, cash_ratio], dtype=np.float32)
        ])

        return observation.astype(np.float32)


    def reset(self):

        if self.episode_length is None:
            self.index = 0
        else:
            max_start = len(self.data) - self.episode_length
            self.index = self.rng.integers(0, max_start)

        self.steps_elapsed = 0
        self.done = False

        self.portfolio = Portfolio(self.initial_capital)

        observation = self._get_observation()

        info = {
            "date": self.data.iloc[self.index]["Date"],
            "equity": self.portfolio.get_equity(
                self.data.iloc[self.index]["Close"]
            ),
            "start_index": self.index
        }

        return observation, info


    def step(self, action):

        if self.done:
            raise RuntimeError("Episode has ended. Call reset().")

        if self.index >= len(self.data) - 1:
            raise RuntimeError("No more trading sessions available")

        if not np.isscalar(action) or not np.isfinite(action) or int(action) != action:
            raise ValueError("Action must be an integer")

        action = int(action)

        if not 0 <= action < len(self.ACTIONS):
            raise ValueError("Invalid action")

        current_row = self.data.iloc[self.index]

        next_row = self.data.iloc[self.index + 1]

        # Equity at today's close, before the transition.
        equity_before = self.portfolio.get_equity(
            float(current_row["Close"])
        )

        # 1. Process tomorrow's dividend entitlement.
        # Shares held at today's close are eligible.
        dividend = float(next_row["Dividends"])

        if dividend > 0:
            dividend_info = self.portfolio.receive_dividend(dividend)
        else:
            dividend_info = None

        # 2. Execute the agent's action at tomorrow's Open.
        execution_price = float(next_row["Open"])

        trade_info = self.portfolio.rebalance(
            target_allocation=self.ACTIONS[action],
            price=execution_price,
            fee_rate=self.fee_rate
        )

        # 3. Mark portfolio to market at tomorrow's Close.
        close_price = float(next_row["Close"])
        equity_after = self.portfolio.get_equity(close_price)

        if not np.isfinite(equity_after) or equity_after <= 0:
            raise RuntimeError("Invalid portfolio equity")

        if self.portfolio.cash < -1e-8:
            raise RuntimeError("Negative cash balance")

        if self.portfolio.shares < -1e-8:
            raise RuntimeError("Negative share balance")

        # 4. Calculate reward.
        reward = np.log(equity_after / equity_before)

        if not np.isfinite(reward):
            raise RuntimeError("Invalid reward")

        # 5. Advance environment.
        self.index += 1
        self.steps_elapsed += 1
        
        terminated = False
        
        if self.episode_length is None:
            terminated = self.index == len(self.data) - 1
            truncated = False
        else:
            truncated = self.steps_elapsed >= self.episode_length
        
        self.done = terminated or truncated

        observation = self._get_observation()

        info = {
            "date": next_row["Date"],
            "action": action,
            "target_allocation": self.ACTIONS[action],
            "execution_price": execution_price,
            "close_price": close_price,
            "dividend": dividend,
            "dividend_info": dividend_info,
            "trade": trade_info,
            "equity_before": equity_before,
            "equity_after": equity_after,
            "reward": reward
        }

        return observation, reward, terminated, truncated, info


env_data = normalized_df.iloc[WINDOW - 1:].reset_index(drop=True)

env_data = env_data[
    env_data["Date"] < TRAIN_END
].reset_index(drop=True)

env = StockTradingEnv(
    data=env_data,
    market_observations=train_observations,
    initial_capital=INITIAL_CAPITAL,
    fee_rate=0.001,
    episode_length=252,
    seed=42
)

# for episode in range(3):

#     obs, info = env.reset()

#     start_date = info["date"]

#     terminated = False
#     truncated = False
#     steps = 0

#     while not (terminated or truncated):

#         action = np.random.randint(0, 5)

#         obs, reward, terminated, truncated, info = env.step(action)

#         steps += 1

#     print(
#         f"Episode {episode + 1} | "
#         f"Start: {start_date.date()} | "
#         f"End: {info['date'].date()} | "
#         f"Steps: {steps} | "
#         f"Terminated: {terminated} | "
#         f"Truncated: {truncated}"
#     )

from req.DQNNN import DQNNN
from req.Replay2 import Replay2
import numpy as np
import time
from copy import deepcopy

STATE_DIM = 142
ACTION_DIM = 5

ACTIONS = [0.0, 0.25, 0.50, 0.75, 1.0]

# QValue and Target network instances
QValueNetwork = DQNNN([STATE_DIM, 128, 128, ACTION_DIM])
targetNetwork = deepcopy(QValueNetwork)

# hyper-parameters
episodes = 500
gamma = 0.99
epsilon = 1.0
trainStep = 0
MSEloss = 0

copyAt = 50 # when to copy the Q network weights to target network
print(copyAt)
time.sleep(0.5)

batchSize = 256
replay = Replay2(batchSize)

for episode in range(episodes):
    
    epsilon = max(0.05, epsilon * 0.995)
    observation, info = env.reset()
    terminated = False
    truncated = False
    episodeReward = 0.0

    while not (terminated or truncated):
        qValues = QValueNetwork.interact(observation)

        if np.random.random() < epsilon:
            action = np.random.choice(ACTION_DIM)
        else:
            action = np.argmax(qValues[0])

        prevObs = observation
        observation, reward, terminated, truncated, info = env.step(action)

        episodeReward+=reward
        replay.jotDown(prevObs, action, reward, observation, terminated)

        if (len(replay.samples) < 3000):
            continue
        
        states, actions, rewards, next_states, dones = replay.prepareData()
        
        Qvals, _ = QValueNetwork.getQvals(states)
        nQvals, _ = targetNetwork.getQvals(next_states)
        
        targQvals = np.max(nQvals, axis=1)

        target = (rewards + gamma * (1-dones) * targQvals)

        # loss
        predQvals = Qvals[np.arange(len(actions)), actions]
        
        sqErrorPerSample = (predQvals - target) ** 2
        MSEloss = np.sum(sqErrorPerSample) / batchSize

        dLdP = (2/batchSize) * (predQvals - target)
        
        dPdZ = np.zeros_like(Qvals)
        dPdZ[np.arange(batchSize), actions] = dLdP

        QValueNetwork.backward(dPdZ)
        QValueNetwork.optimize()

        trainStep+=1
        
        if trainStep % copyAt == 0:
            targetNetwork = deepcopy(QValueNetwork)
            print(" .", end="")

    print("\n", f"episode: {episode:03}", f" loss: {MSEloss:12.6f}", f" epsilon: {epsilon:8.6f}", f" reward: {episodeReward:6.3f}", end="")

print("\ntesting\n")

# Prepare test data
test_env_data = normalized_df.iloc[WINDOW - 1:].copy()
test_env_data = test_env_data[
    test_env_data["Date"] >= TRAIN_END
].reset_index(drop=True)

assert len(test_env_data) == len(test_observations)

test_env = StockTradingEnv(
    data=test_env_data,
    market_observations=test_observations,
    initial_capital=INITIAL_CAPITAL,
    fee_rate=0.001,
    episode_length=None
)

observation, info = test_env.reset()

agent_equity = [INITIAL_CAPITAL]
agent_dates = [info["date"]]
agent_actions = []

terminated = False
truncated = False

while not (terminated or truncated):

    # Pure greedy policy: no exploration
    qValues = QValueNetwork.interact(observation)
    action = int(np.argmax(qValues[0]))

    agent_actions.append(action)

    observation, reward, terminated, truncated, info = test_env.step(action)

    current_price = test_env.data.iloc[test_env.index]["Close"]
    equity = test_env.portfolio.get_equity(current_price)

    agent_equity.append(equity)
    agent_dates.append(test_env.data.iloc[test_env.index]["Date"])

agent_equity = np.array(agent_equity)
agent_dates = pd.to_datetime(agent_dates)

print("Agent testing completed.")
print("Initial equity:", agent_equity[0])
print("Final equity:", agent_equity[-1])

benchmark = Portfolio(INITIAL_CAPITAL)

buyhold_equity = [INITIAL_CAPITAL]

for i in range(len(test_env_data) - 1):

    current_row = test_env_data.iloc[i]
    next_row = test_env_data.iloc[i + 1]

    # Account for dividends
    dividend = next_row["Dividends"]

    if dividend > 0:
        benchmark.receive_dividend(dividend)

    # Buy at the first available execution price
    if i == 0:
        benchmark.rebalance(
            target_allocation=1.0,
            price=next_row["Open"],
            fee_rate=0.001
        )

    # Mark portfolio at closing price
    equity = benchmark.get_equity(next_row["Close"])
    buyhold_equity.append(equity)

buyhold_equity = np.array(buyhold_equity)
cash_equity = np.full(len(agent_equity), INITIAL_CAPITAL)

def calculate_metrics(equity):

    returns = equity[1:] / equity[:-1] - 1.0

    cumulative_return = equity[-1] / equity[0] - 1.0

    running_max = np.maximum.accumulate(equity)
    drawdowns = equity / running_max - 1.0

    max_drawdown = np.min(drawdowns)

    sharpe = (
        np.sqrt(252) * np.mean(returns) / np.std(returns, ddof=1)
        if len(returns) > 1 and np.std(returns, ddof=1) > 0
        else 0.0
    )

    return {
        "Final Equity": equity[-1],
        "Cumulative Return": cumulative_return,
        "Maximum Drawdown": max_drawdown,
        "Sharpe Ratio": sharpe
    }


results = {
    "Stocky": calculate_metrics(agent_equity),
    "Buy & Hold": calculate_metrics(buyhold_equity),
    "Cash": calculate_metrics(cash_equity)
}

results_df = pd.DataFrame(results).T

print("\nPERFORMANCE COMPARISON")
print(results_df.to_string(float_format=lambda x: f"{x:.4f}"))

import matplotlib.pyplot as plt

plt.figure(figsize=(14, 7))

plt.plot(agent_dates, agent_equity, label="Stocky")
plt.plot(agent_dates, buyhold_equity, label="Buy & Hold")
plt.plot(agent_dates, cash_equity, label="Cash")

plt.title("Stocky vs Benchmarks — AAPL")
plt.xlabel("Date")
plt.ylabel("Portfolio Equity ($)")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()