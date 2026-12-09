import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import yfinance as yf

from req.Envir import StockTradingEnv
from req.portfolio import Portfolio

from req.DQNNN import DQNNN
from req.Replay2 import Replay2
import time
from copy import deepcopy

# specifying the ticker and start date for the yfinance data
TICKER = "IBM"
START_DATE = "1970-02-02"
END_DATE = "2022-01-01"

# the look back window for the networks in DQN
WINDOW = 43
INITIAL_CAPITAL = 10_000.0 # principle portfolio cash

env = StockTradingEnv(
    ticker=TICKER,
    initial_capital=INITIAL_CAPITAL,
    fee_rate=0.001,
    episode_length=252,
    seed=42,
    train_end=END_DATE
)

STATE_DIM = 142
ACTION_DIM = 5

ACTIONS = [0.0, 0.25, 0.50, 0.75, 1.0]

# QValue and Target network instances
QValueNetwork = DQNNN([STATE_DIM, 64, 64, ACTION_DIM])
targetNetwork = deepcopy(QValueNetwork)

# hyper-parameters
episodes = 500
gamma = 0.99
epsilon = 1.0
trainStep = 0
MSEloss = 0

copyAt = 70 # when to copy the Q network weights to target network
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

print("\nTesting\n")

env.switch_state()

observation, info = env.reset()

agent_equity = [INITIAL_CAPITAL]
agent_dates = [info["date"]]
agent_actions = []

terminated = False
truncated = False

while not (terminated or truncated):

    qValues = QValueNetwork.interact(observation)
    action = int(np.argmax(qValues[0]))

    agent_actions.append(action)

    observation, reward, terminated, truncated, info = env.step(action)

    agent_equity.append(info["equity_after"])
    agent_dates.append(info["date"])

agent_equity = np.array(agent_equity)
agent_dates = pd.to_datetime(agent_dates)

print("Agent testing completed.")
print("Initial equity:", agent_equity[0])
print("Final equity:", agent_equity[-1])

benchmark = Portfolio(INITIAL_CAPITAL)
buyhold_equity = [INITIAL_CAPITAL]

test_env_data = env.data






from collections import defaultdict

ACTIONS = [0.0, 0.25, 0.50, 0.75, 1.0]

FEE_RATE = 0.001

BEAM_WIDTH_PER_BUCKET = 10
ALLOCATION_BUCKETS = 20


def clone_portfolio(portfolio):
    new = Portfolio(INITIAL_CAPITAL)
    new.cash = portfolio.cash
    new.shares = portfolio.shares
    new.dividend_receivable = portfolio.dividend_receivable
    return new


def get_allocation_bucket(portfolio, price):
    allocation = portfolio.get_allocation(price)
    return int(round(allocation * ALLOCATION_BUCKETS))


def hindsight_oracle(data):

    # Each candidate contains its own portfolio and action sequence.
    initial = {
        "portfolio": Portfolio(INITIAL_CAPITAL),
        "actions": []
    }

    beam = [initial]

    for i in range(len(data) - 1):

        current_row = data.iloc[i]
        next_row = data.iloc[i + 1]

        expanded = []

        for candidate in beam:

            for action_index, target_allocation in enumerate(ACTIONS):

                portfolio = clone_portfolio(candidate["portfolio"])

                # 1. Accrue dividend entitlement before execution.
                dividend = next_row["Dividends"]

                if dividend > 0:
                    portfolio.receive_dividend(dividend)

                # 2. Execute at next day's Open.
                portfolio.rebalance(
                    target_allocation=target_allocation,
                    price=next_row["Open"],
                    fee_rate=FEE_RATE
                )

                # 3. Mark to market at next day's Close.
                equity = portfolio.get_equity(next_row["Close"])

                new_actions = candidate["actions"] + [action_index]

                expanded.append({
                    "portfolio": portfolio,
                    "actions": new_actions,
                    "equity": equity,
                    "allocation": portfolio.get_allocation(next_row["Close"])
                })

        # Preserve strong candidates across different allocation states.
        buckets = defaultdict(list)

        for candidate in expanded:

            bucket = int(round(
                candidate["allocation"] * ALLOCATION_BUCKETS
            ))

            buckets[bucket].append(candidate)

        beam = []

        for bucket_candidates in buckets.values():

            bucket_candidates.sort(
                key=lambda x: x["equity"],
                reverse=True
            )

            beam.extend(
                bucket_candidates[:BEAM_WIDTH_PER_BUCKET]
            )

        # Global beam-size limit.
        beam.sort(
            key=lambda x: x["equity"],
            reverse=True
        )

        beam = beam[:BEAM_WIDTH_PER_BUCKET * (ALLOCATION_BUCKETS + 1)]

    # Select the candidate with the highest final equity.
    best = max(beam, key=lambda x: x["equity"])

    return best["actions"], best["equity"]


def replay_oracle(data, actions):

    portfolio = Portfolio(INITIAL_CAPITAL)

    equity_curve = [INITIAL_CAPITAL]

    for i, action_index in enumerate(actions):

        next_row = data.iloc[i + 1]

        if next_row["Dividends"] > 0:
            portfolio.receive_dividend(next_row["Dividends"])

        portfolio.rebalance(
            target_allocation=ACTIONS[action_index],
            price=next_row["Open"],
            fee_rate=FEE_RATE
        )

        equity = portfolio.get_equity(next_row["Close"])

        equity_curve.append(equity)

    return np.array(equity_curve)


# Generate hindsight oracle.
oracle_actions, oracle_final_equity = hindsight_oracle(test_env_data)

oracle_equity = replay_oracle(test_env_data, oracle_actions)

print("\nHINDSIGHT ORACLE")
print("Final equity:", oracle_final_equity)
print("Number of decisions:", len(oracle_actions))
print("Oracle actions:", {
    f"{allocation:.0%}": oracle_actions.count(i)
    for i, allocation in enumerate(ACTIONS)
})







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
    "Cash": calculate_metrics(cash_equity),
    "Hindsight Oracle": calculate_metrics(oracle_equity)
}

results_df = pd.DataFrame(results).T

print("\nPERFORMANCE COMPARISON")
print(results_df.to_string(float_format=lambda x: f"{x:.4f}"))

results_df = pd.DataFrame(results).T

print("\nPERFORMANCE COMPARISON")
print(results_df.to_string(float_format=lambda x: f"{x:.4f}"))

import matplotlib.pyplot as plt

plt.figure(figsize=(15, 8))

plt.plot(agent_dates, agent_equity, label="Stocky", linewidth=1.5)
plt.plot(agent_dates, buyhold_equity, label="Buy & Hold", linewidth=1.5)
plt.plot(agent_dates, cash_equity, label="Cash", linewidth=1.5)

plt.plot(
    agent_dates,
    oracle_equity,
    label="Hindsight Oracle",
    linewidth=2,
    linestyle="--"
)

plt.title("Stocky vs Benchmarks vs Hindsight Oracle — IBM")
plt.xlabel("Date")
plt.ylabel("Portfolio Equity ($)")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()