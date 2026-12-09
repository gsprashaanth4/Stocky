import numpy as np
import pandas as pd

from req.portfolio import Portfolio
from req.data import download_stock
from req.features import calculate_features
from req.windowd import create_observation_windows
from req.normalization import FeatureNormalizer

class StockTradingEnv:

    ACTIONS = [0.0, 0.25, 0.50, 0.75, 1.0]

    def __init__(
        self,
        ticker,
        initial_capital=10000.0,
        fee_rate=0.001,
        episode_length=252,
        window=20,
        seed=None,
        train_end=None,
        start="2000-01-01",
        end=None
    ):

        if ticker is None:
            raise RuntimeError("Invalid ticker")
        
        self.ticker = ticker
        self.WINDOW = window

        self.initial_capital = initial_capital
        self.fee_rate = fee_rate

        # download data and compute features
        self.raw_df = download_stock(ticker, start=start, end=end)
        self.feature_df = calculate_features(self.raw_df)

        # split with given train_end or 80/20 for train/test
        if train_end is None:
            split_idx = int(len(self.feature_df) * 0.8)
            self.train_end = self.feature_df.iloc[split_idx]["Date"]
        else:
            self.train_end = pd.Timestamp(train_end)

        self.train_df = self.feature_df[
            self.feature_df["Date"] < self.train_end
        ].copy()

        self.test_df = self.feature_df[
            self.feature_df["Date"] >= self.train_end
        ].copy()

        if self.train_df.empty or self.test_df.empty:
            raise RuntimeError("Invalid train/test split")

        # fit normalizer on the training data
        self.normalizer = FeatureNormalizer(clip_value=5.0)
        self.normalizer.fit(self.train_df)

        self.normalized_train_df = self.normalizer.transform(
            self.train_df
        )
        
        self.normalized_test_df = self.normalizer.transform(
            self.test_df
        )

        # combine normalized stuff for windows construction
        self.normalized_df = pd.concat(
            [self.normalized_train_df, self.normalized_test_df],
            ignore_index=True
        ).sort_values("Date").reset_index(drop=True)
        
        # compute observation windows
        self.market_observations = create_observation_windows(
            self.normalized_df,
            self.WINDOW
        )

        # computing the dataframe of window's corresponding dates
        observation_dates = self.normalized_df["Date"].iloc[
            self.WINDOW - 1:
        ].reset_index(drop=True)

        train_mask = observation_dates < self.train_end
        test_mask = observation_dates >= self.train_end

        self.train_observations = self.market_observations[
            train_mask.to_numpy()
        ]
        
        self.test_observations = self.market_observations[
            test_mask.to_numpy()
        ]

        # train and test env data (features) for the network input
        self.train_env_data = self.normalized_df.iloc[
            self.WINDOW - 1:
        ].reset_index(drop=True)
        
        self.train_env_data = self.train_env_data[
            self.train_env_data["Date"] < self.train_end
        ].reset_index(drop=True)
        
        self.test_env_data = self.normalized_df.iloc[
            self.WINDOW - 1:
        ].reset_index(drop=True)
        
        self.test_env_data = self.test_env_data[
            self.test_env_data["Date"] >= self.train_end
        ].reset_index(drop=True)

        # validations
        if len(self.train_env_data) != len(self.train_observations):
            raise ValueError("Training data/observation mismatch")
        
        if len(self.test_env_data) != len(self.test_observations):
            raise ValueError("Testing data/observation mismatch")
        
        if len(self.train_env_data) < 2 or len(self.test_env_data) < 2:
            raise ValueError("Insufficient data")
        
        # episode configuration.
        self.train_episode_length = episode_length
        
        if episode_length is not None:
            if episode_length <= 0 or episode_length >= len(self.train_env_data):
                raise ValueError("Invalid episode length")

        self.rng = np.random.default_rng(seed)
        
        # init in training mode.
        self.train_state = True
        
        self.data = self.train_env_data
        self.market_observations = self.train_observations
        self.episode_length = self.train_episode_length
        
        self.index = 0
        self.steps_elapsed = 0
        
        self.portfolio = None
        self.done = False



    def switch_state(self):
        
        self.train_state = not self.train_state
        
        if self.train_state:
        
            self.data = self.train_env_data
            self.market_observations = self.train_observations
            self.episode_length = self.train_episode_length
        
        else:
        
            self.data = self.test_env_data
            self.market_observations = self.test_observations
        
            # testing runs through the entire test period.
            self.episode_length = None
        
        # Require a fresh reset after switching.
        self.done = True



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
                float(self.data.iloc[self.index]["Close"])
            ),
            "start_index": self.index
        }
        
        return observation, info



    def step(self, action):

        if self.done:
            raise RuntimeError("Episode has ended. Call reset().")

        if self.index >= len(self.data) - 1:
            raise RuntimeError("No more trading sessions available")

        if (
            not np.isscalar(action)
            or not np.isfinite(action) 
            or int(action) != action
        ):
            raise ValueError("Action must be an integer")

        action = int(action)

        if not 0 <= action < len(self.ACTIONS):
            raise ValueError("Invalid action")

        current_row = self.data.iloc[self.index]
        next_row = self.data.iloc[self.index + 1]

        # equity at today's close, before the transition.
        equity_before = self.portfolio.get_equity(
            float(current_row["Close"])
        )

        # process tomorrow's dividend entitlement, shares held at today's close are eligible.
        dividend = float(next_row["Dividends"])

        if dividend > 0:
            dividend_info = self.portfolio.receive_dividend(dividend)
        else:
            dividend_info = None

        # execute the agent's action at tomorrow's Open.
        execution_price = float(next_row["Open"])

        trade_info = self.portfolio.rebalance(
            target_allocation=self.ACTIONS[action],
            price=execution_price,
            fee_rate=self.fee_rate
        )

        # mark portfolio to market at tomorrow's Close.
        close_price = float(next_row["Close"])
        equity_after = self.portfolio.get_equity(close_price)

        if not np.isfinite(equity_after) or equity_after <= 0:
            raise RuntimeError("Invalid portfolio equity")

        if self.portfolio.cash < -1e-8:
            raise RuntimeError("Negative cash balance")

        if self.portfolio.shares < -1e-8:
            raise RuntimeError("Negative share balance")

        reward = np.log(equity_after / equity_before)

        if not np.isfinite(reward):
            raise RuntimeError("Invalid reward")

        # advance environment.
        self.index += 1
        self.steps_elapsed += 1
        
        terminated = False
        truncated = False
        
        if self.episode_length is None:
            terminated = self.index == len(self.data) - 1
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