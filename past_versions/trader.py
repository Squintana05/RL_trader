import os
import time
import math
import random
from datetime import datetime, timedelta
from tqdm import tqdm
from collections import deque, namedtuple

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator
from ta.volatility import AverageTrueRange

# ----------------------------
# Configuración global
# ----------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)

TICKER = "SPY"
HIST_PERIOD = "10y"
INTERVAL = "1d"
WINDOW = 90
FEATURE_LIST = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# --- Tickers a analizar ---
SP500_TICKERS = [
    "AAPL","MSFT","NVDA","META","GOOG","TSLA","AMD",
    "AVGO","NFLX","INTC","CRM","ADBE","PYPL","CSCO","ORCL",
    "QCOM","TXN","AMAT","MU","SHOP","UBER","ABNB"
]

# --- Tickers para entrenamiento multi-asset (variedad de sectores) ---
# Así el modelo aprende patrones generales, no solo SPY
TRAINING_TICKERS = [
    "SPY",   # mercado general
    "AAPL",  # tech large cap
    "MSFT",  # tech large cap
    "NVDA",  # semiconductores (alta volatilidad)
    "GOOG",  # tech mega cap
    "META",  # tech/social
    "TSLA",  # auto/tech (muy volátil)
    "JPM",   # financiero
    "JNJ",   # salud/defensivo
    "XOM",   # energía
]

# PPO hyperparams
PPO_EPOCHS = 36
PPO_STEPS_PER_EPOCH = 1500
PPO_MINIBATCH_SIZE = 64
PPO_UPDATE_EPOCHS = 8
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3
ENTROPY_COEF = 0.05
VALUE_COEF = 0.5
MAX_GRAD_NORM = 0.5

# Trading env params
INITIAL_BUDGET = 10000.0
TRANSACTION_COST = 0.0005
SLIPPAGE = 0.0005

# Live RL params
RL_LIVE_UPDATE_STEPS = 50
ACTION_THRESHOLD = 0.1

# ----------------------------
# Utilities: metrics
# ----------------------------
def sharpe_ratio(returns, risk_free=0.0):
    mean = np.mean(returns - risk_free)
    std = np.std(returns)
    return (mean / (std + 1e-9)) * math.sqrt(252) if std > 0 else 0.0

def max_drawdown(portfolio_values):
    peak = -np.inf
    max_dd = 0.0
    for v in portfolio_values:
        if v > peak:
            peak = v
        dd = (peak - v) / (peak + 1e-9)
        if dd > max_dd:
            max_dd = dd
    return max_dd

# ----------------------------
# Feature engineering
# ----------------------------
def download_and_features(ticker=TICKER, period=HIST_PERIOD, interval=INTERVAL, auto_adjust=True, verbose=False):
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=auto_adjust, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
        if 'Adj Close' in df.columns:
            df = df.drop(columns=['Adj Close'])
    if verbose:
        print(df.head())

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df['Volume'] = df['Volume'].fillna(0)
    df.dropna(subset=['Close', 'High', 'Low', 'Open'], inplace=True)
    if verbose:
        print("Datos después de limpieza inicial (filas):", df.shape[0])
    if df.empty:
        raise RuntimeError("No data downloaded or all data was invalid after initial cleaning.")

    close = df['Close'].squeeze()
    n = len(df)
    def safe_win(w):
        return max(1, min(int(w), n))

    df['log_return'] = np.log(close).diff()
    df['return'] = close.pct_change()

    try:
        rsi_w = safe_win(14)
        df['RSI'] = RSIIndicator(close, window=rsi_w).rsi()
        if rsi_w < 5:
            df.loc[:, 'RSI'] = df['RSI'].where(df.index.size >= 5, np.nan)
    except Exception as e:
        df['RSI'] = np.nan

    try:
        df['EMA_10'] = EMAIndicator(close, window=safe_win(10)).ema_indicator()
    except:
        df['EMA_10'] = np.nan
    try:
        df['EMA_50'] = EMAIndicator(close, window=safe_win(50)).ema_indicator()
    except:
        df['EMA_50'] = np.nan

    try:
        macd = MACD(close)
        df['MACD'] = macd.macd()
    except:
        df['MACD'] = np.nan

    try:
        atr_w = safe_win(14)
        if atr_w < 2:
            df['ATR'] = np.nan
        else:
            df['ATR'] = AverageTrueRange(df['High'], df['Low'], df['Close'], window=atr_w).average_true_range()
    except:
        df['ATR'] = np.nan

    df['vol_rolling'] = df['return'].rolling(window=min(20, n)).std()
    df['momentum_5'] = close.pct_change(5)
    df['momentum_10'] = close.pct_change(10)
    df['volatility_10'] = df['return'].rolling(10).std()
    df['volatility_20'] = df['return'].rolling(20).std()
    df['volume_change'] = df['Volume'].pct_change()
    df['price_range'] = (df['High'] - df['Low']) / df['Close']

    cols_to_check = ['Close', 'Volume', 'RSI', 'EMA_50', 'ATR', 'vol_rolling', 'log_return']
    df_cleaned = df.dropna(subset=cols_to_check)
    if verbose:
        print(f"Datos después de la limpieza final (filas): {df_cleaned.shape[0]}")
    if df_cleaned.shape[0] < WINDOW:
        raise RuntimeError(
            f"Data set is too small ({df_cleaned.shape[0]} rows) after cleaning. "
            f"Increase HIST_PERIOD or reduce WINDOW ({WINDOW})."
        )
    return df_cleaned


def build_feature_matrix(df):
    feats = [
       'Close','Volume',
       'return','log_return',
       'RSI','EMA_10','EMA_50','MACD',
       'ATR','vol_rolling',
       'momentum_5','momentum_10',
       'volatility_10','volatility_20',
       'volume_change','price_range'
    ]
    global FEATURE_LIST
    FEATURE_LIST = feats
    arr = df[feats].values.astype(np.float32)
    return arr

# ----------------------------
# Trading environment
# ----------------------------
class TradingEnv:
    def __init__(self, feat_array, timestamps, window=WINDOW, initial_budget=INITIAL_BUDGET,
                 transaction_cost=TRANSACTION_COST, slippage=SLIPPAGE, device=DEVICE,
                 rolling_scale=True):
        self.X = feat_array
        self.timestamps = timestamps
        self.window = window
        self.t0 = window
        self.pos = 0.0
        self.cash = initial_budget
        self.shares = 0.0
        self.portfolio_value = initial_budget
        self.initial_budget = initial_budget
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.device = device
        self.rolling_scale = rolling_scale
        self.reset()

    def reset(self, start_idx=None):
        self.idx = self.t0 if start_idx is None else start_idx
        self.pos = 0.0
        self.cash = self.initial_budget
        self.shares = 0.0
        self.portfolio_value = self.initial_budget
        self.history = {'pv': [], 'actions': [], 'prices': []}
        return self._get_obs()

    def _rolling_standardize(self, arr_window):
        mean = np.mean(arr_window, axis=0, keepdims=True)
        std = np.std(arr_window, axis=0, keepdims=True) + 1e-9
        return (arr_window - mean)/std

    def _get_obs(self):
        raw = self.X[self.idx - self.window:self.idx]
        if self.rolling_scale:
            scaled = self._rolling_standardize(raw)
        else:
            scaled = raw
        return scaled.astype(np.float32)

    def step(self, action):
        target = float(np.clip(action, -1.0, 1.0))
        price = float(self.X[self.idx, FEATURE_LIST.index('Close')])
        current_value = self.shares * price
        target_value = target * self.portfolio_value
        delta_value = target_value - current_value
        trade_price = price * (1.0 + self.slippage * np.sign(delta_value))
        trade_shares = delta_value / (trade_price + 1e-9)
        cost = abs(delta_value) * self.transaction_cost
        self.cash -= trade_shares * trade_price + cost
        self.shares += trade_shares

        if self.idx + 1 >= len(self.X):
            done = True
            return None, 0, done, {}

        prev_portfolio_value = self.portfolio_value
        new_price = float(self.X[self.idx + 1, FEATURE_LIST.index('Close')])
        self.portfolio_value = self.cash + self.shares * new_price
        self.pos = target

        reward = (self.portfolio_value - prev_portfolio_value) / (prev_portfolio_value + 1e-9)
        reward = np.clip(reward, -1, 1)

        done = (self.idx >= len(self.X) - 2)
        self.idx += 1

        obs = self._get_obs() if not done else None
        self.history['pv'].append(self.portfolio_value)
        self.history['actions'].append(target)
        self.history['prices'].append(new_price)

        return obs, reward, done, {'pv': self.portfolio_value, 'price': new_price}

# ----------------------------
# Neural network
# ----------------------------
class CNN_LSTM_Backbone(nn.Module):
    def __init__(self, num_features, cnn_filters=64, lstm_hidden=128, lstm_layers=1, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(num_features, cnn_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(cnn_filters, lstm_hidden, num_layers=lstm_layers, batch_first=True)
        self.lstm_hidden = lstm_hidden

    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.relu(self.conv(x))
        x = x.permute(0,2,1)
        out, (h, c) = self.lstm(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        return last

class ActorCritic(nn.Module):
    def __init__(self, num_features, cnn_filters=64, lstm_hidden=128, action_dim=1):
        super().__init__()
        self.backbone = CNN_LSTM_Backbone(num_features, cnn_filters, lstm_hidden)
        self.actor_mean = nn.Linear(lstm_hidden, action_dim)
        self.actor_logstd = nn.Parameter(torch.full((action_dim,), -1.0))
        self.critic = nn.Linear(lstm_hidden, 1)

    def forward(self, x):
        feat = self.backbone(x)
        mean = torch.tanh(self.actor_mean(feat))
        std = torch.exp(self.actor_logstd)
        value = self.critic(feat)
        return mean, std, value

    def act(self, x):
        mean, std, value = self.forward(x)
        action = mean
        logp = gaussian_log_prob(mean, std, action)
        return action, logp, value

# ----------------------------
# PPO
# ----------------------------
Transition = namedtuple('Transition', ['obs', 'action', 'logp', 'reward', 'done', 'value'])

class RolloutBuffer:
    def __init__(self):
        self.reset()
    def add(self, *args):
        self.buffer.append(Transition(*args))
    def reset(self):
        self.buffer = []
    def get(self):
        return self.buffer

def gaussian_log_prob(mean, std, actions):
    var = std ** 2
    logp = -0.5 * (((actions - mean) ** 2) / (var + 1e-9) + 2 * torch.log(std + 1e-9) + math.log(2*math.pi))
    return logp.sum(-1, keepdim=True)

def compute_gae(rewards, values, dones, gamma=GAMMA, lam=LAMBDA):
    values = np.append(values, 0.0)
    gae = 0.0
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step+1] * (1 - dones[step]) - values[step]
        gae = delta + gamma * lam * (1 - dones[step]) * gae
        returns.insert(0, gae + values[step])
    return returns

def ppo_update(model, optimizer_actor, optimizer_critic, batch_obs, batch_actions,
               batch_logp_old, batch_returns, batch_values,
               clip_eps=CLIP_EPS, update_epochs=PPO_UPDATE_EPOCHS, minibatch_size=PPO_MINIBATCH_SIZE):
    obs = torch.tensor(batch_obs, dtype=torch.float32, device=DEVICE)
    actions = torch.tensor(batch_actions, dtype=torch.float32, device=DEVICE)
    old_logp = torch.tensor(batch_logp_old, dtype=torch.float32, device=DEVICE)
    returns = torch.tensor(batch_returns, dtype=torch.float32, device=DEVICE)
    values_old = torch.tensor(batch_values, dtype=torch.float32, device=DEVICE)
    dataset_size = obs.shape[0]

    for epoch in range(update_epochs):
        idxs = np.arange(dataset_size)
        np.random.shuffle(idxs)
        for start in range(0, dataset_size, minibatch_size):
            mb_idx = idxs[start:start + minibatch_size]
            mb_obs = obs[mb_idx]
            mb_actions = actions[mb_idx]
            mb_old_logp = old_logp[mb_idx]
            mb_returns = returns[mb_idx]
            mb_values_old = values_old[mb_idx]

            mean, std, value = model(mb_obs)
            logp = gaussian_log_prob(mean, std, mb_actions)
            ratio = torch.exp(logp - mb_old_logp)
            advantage = mb_returns - mb_values_old
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            advantage = advantage.detach()

            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(value, mb_returns)
            entropy = 0.5 * (1.0 + math.log(2 * math.pi)) + torch.log(std)
            entropy = entropy.sum(-1).mean()
            total_loss = actor_loss + VALUE_COEF * critic_loss - ENTROPY_COEF * entropy

            optimizer_actor.zero_grad()
            optimizer_critic.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer_actor.step()
            optimizer_critic.step()

def ppo_update_from_buffer(model, optimizer_actor, optimizer_critic, buffer):
    transitions = buffer.get()
    if not transitions:
        return
    rewards = np.array([t.reward for t in transitions], dtype=np.float32)
    dones = np.array([t.done for t in transitions], dtype=np.float32)
    values = np.array([t.value for t in transitions], dtype=np.float32).squeeze()
    if values.ndim == 0:
        values = np.array([values.item()])
    returns = compute_gae(rewards, values, dones, GAMMA, LAMBDA)
    returns = np.array(returns, dtype=np.float32)
    batch_obs = np.array([t.obs for t in transitions], dtype=np.float32)
    batch_actions = np.array([t.action for t in transitions], dtype=np.float32)
    batch_logp_old = np.array([t.logp for t in transitions], dtype=np.float32).reshape(-1,1)
    batch_values = values.reshape(-1,1)
    ppo_update(model, optimizer_actor, optimizer_critic, batch_obs, batch_actions,
               batch_logp_old, returns.reshape(-1,1), batch_values)
    buffer.reset()

# ----------------------------
# Training loop
# ----------------------------
def train_ppo(env, model, total_steps=PPO_STEPS_PER_EPOCH, epochs=PPO_EPOCHS, device=DEVICE):
    optimizer_actor = optim.Adam([p for n,p in model.named_parameters() if 'critic' not in n], lr=ACTOR_LR)
    optimizer_critic = optim.Adam(model.parameters(), lr=CRITIC_LR)

    for epoch in tqdm(range(epochs), desc="Training"):
        buffer = RolloutBuffer()
        obs = env.reset()
        while len(buffer.buffer) < total_steps:
            ob = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                mean, std, value = model(ob)
                eps = torch.randn_like(mean).to(device)
                action = (mean + eps * std).cpu().numpy().ravel()
                logp = gaussian_log_prob(mean, std, torch.tensor(action, dtype=torch.float32).unsqueeze(0).to(device))
                logp_detached = logp.cpu().numpy().ravel()
                val_detached = value.cpu().numpy().ravel()
            next_obs, reward, done, info = env.step(action[0])
            buffer.add(obs, action, logp_detached, reward, done, val_detached)
            obs = next_obs if next_obs is not None else env.reset()
        ppo_update_from_buffer(model, optimizer_actor, optimizer_critic, buffer)
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f"ppo_epoch_{epoch+1}.pt"))
    return model

# ----------------------------
# NUEVO: Entrenamiento multi-ticker
# Entrena el mismo modelo en múltiples activos para aprender
# patrones generales del mercado, no solo comportamiento de SPY
# ----------------------------
def train_multi_ticker(tickers=TRAINING_TICKERS):
    print(f"\n{'='*55}")
    print(f"  ENTRENAMIENTO MULTI-TICKER ({len(tickers)} activos)")
    print(f"  {', '.join(tickers)}")
    print(f"{'='*55}")

    all_train_envs = []
    all_test_envs = []
    valid_tickers = []

    for t in tickers:
        try:
            print(f"  Descargando {t}...", end=" ")
            df = download_and_features(t, period=HIST_PERIOD, interval=INTERVAL, verbose=False)
            feats = build_feature_matrix(df)
            timestamps = df.index.to_pydatetime()
            split = int(len(feats) * 0.8)
            train_env = TradingEnv(feats[:split], timestamps[:split], window=WINDOW)
            test_env  = TradingEnv(feats[split:], timestamps[split:], window=WINDOW)
            all_train_envs.append(train_env)
            all_test_envs.append(test_env)
            valid_tickers.append(t)
            print(f"OK ({len(feats)} filas)")
        except Exception as e:
            print(f"SKIP ({e})")

    if not all_train_envs:
        raise RuntimeError("No se pudo descargar ningún ticker para entrenamiento.")

    print(f"\n  Entrenando con {len(valid_tickers)} tickers: {', '.join(valid_tickers)}")

    num_features = all_train_envs[0].X.shape[1]
    model = ActorCritic(num_features=num_features).to(DEVICE)
    optimizer_actor = optim.Adam([p for n,p in model.named_parameters() if 'critic' not in n], lr=ACTOR_LR)
    optimizer_critic = optim.Adam(model.parameters(), lr=CRITIC_LR)

    spy_idx = valid_tickers.index("SPY") if "SPY" in valid_tickers else 0
    best_acc = 0.0
    best_state = None

    print()
    for epoch in tqdm(range(PPO_EPOCHS), desc="Multi-Ticker Training"):
        env_idx = random.randint(0, len(all_train_envs) - 1)
        env = all_train_envs[env_idx]

        buffer = RolloutBuffer()
        obs = env.reset()
        while len(buffer.buffer) < PPO_STEPS_PER_EPOCH:
            ob = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                mean, std, value = model(ob)
                eps = torch.randn_like(mean).to(DEVICE)
                action = (mean + eps * std).cpu().numpy().ravel()
                logp = gaussian_log_prob(mean, std, torch.tensor(action, dtype=torch.float32).unsqueeze(0).to(DEVICE))
                logp_detached = logp.cpu().numpy().ravel()
                val_detached = value.cpu().numpy().ravel()
            next_obs, reward, done, info = env.step(action[0])
            buffer.add(obs, action, logp_detached, reward, done, val_detached)
            obs = next_obs if next_obs is not None else env.reset()

        ppo_update_from_buffer(model, optimizer_actor, optimizer_critic, buffer)

        # Evaluar cada 3 epochs y guardar el mejor por accuracy
        if (epoch + 1) % 3 == 0:
            test_m, _, _, _ = backtest_agent(all_test_envs[spy_idx], model)
            acc = test_m['directional_acc']
            tqdm.write(f"  Epoch {epoch+1} — Acc: {acc:.4f} | Sharpe: {test_m['sharpe']:.3f}")
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                torch.save(best_state, os.path.join(CHECKPOINT_DIR, "ppo_best.pt"))
                tqdm.write(f"  *** Nuevo mejor modelo guardado (acc={best_acc:.4f}) ***")

    # Cargar el mejor modelo encontrado durante el entrenamiento
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n  Mejor accuracy alcanzado: {best_acc:.4f}")

    # Evaluar modelo final
    metrics, pvs, prices, actions = backtest_agent(all_test_envs[spy_idx], model)
    print(f"\n  Métricas finales (SPY test):")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}")

    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "ppo_multi_final.pt"))
    print(f"\n  Modelo guardado en {CHECKPOINT_DIR}/ppo_multi_final.pt")
    return model, metrics, pvs, prices, actions, valid_tickers

# ----------------------------
# Backtest
# ----------------------------
def backtest_agent(env, model, render=False):
    obs = env.reset()
    while True:
        ob = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            mean, std, _ = model(ob)
            action = mean.detach().cpu().numpy().ravel()[0]
        obs, reward, done, info = env.step(action)
        if done:
            break

    pvs = np.array(env.history['pv'], dtype=np.float64)
    prices = np.array(env.history['prices'], dtype=np.float64)
    actions = np.array(env.history['actions'], dtype=np.float64)

    if pvs.size >= 2:
        returns = np.diff(pvs) / (pvs[:-1] + 1e-9)
    else:
        returns = np.array([])

    metrics = {
        'final_pv': float(pvs[-1]) if pvs.size > 0 else float(env.initial_budget),
        'total_return': float((pvs[-1] / env.initial_budget) - 1.0) if pvs.size > 0 else 0.0,
        'sharpe': float(sharpe_ratio(returns)) if returns.size > 0 else 0.0,
        'max_drawdown': float(max_drawdown(pvs)) if pvs.size > 0 else 0.0,
        'directional_acc': float(np.mean(np.sign(np.diff(prices)) == np.sign(actions[1:]))) if prices.size > 1 and actions.size > 1 else 0.0
    }
    return metrics, pvs, prices, actions

# ----------------------------
# Señales por ticker
# ----------------------------
def predict_signal_for_ticker(model, ticker):
    try:
        df = download_and_features(ticker, verbose=False)
        feats = build_feature_matrix(df)
        if len(feats) < WINDOW:
            return None
        obs = feats[-WINDOW:]
        obs = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            action, logp, value = model.act(obs)
        action = float(action.cpu().numpy().ravel()[0])
        price = float(df['Close'].iloc[-1])
        volatility = df['Close'].pct_change().rolling(20).std().iloc[-1]
        if pd.isna(volatility):
            volatility = float(df['Close'].pct_change().std())
        else:
            volatility = float(volatility)

        if action > ACTION_THRESHOLD:
            signal = "BUY"
        elif action < -ACTION_THRESHOLD:
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "ticker": ticker,
            "signal": signal,
            "score": action,
            "volatility": volatility,
            "price": price
        }
    except Exception as e:
        print(f"  ERROR en {ticker}: {e}")
        return None

def analyze_market(model):
    results = []
    for ticker in SP500_TICKERS:
        print(f"  Analizando {ticker}...")
        res = predict_signal_for_ticker(model, ticker)
        if res is not None:
            results.append(res)

    if not results:
        print("No se pudo analizar ninguna acción")
        return None

    df = pd.DataFrame(results)

    if "volatility" not in df.columns:
        return None

    df["volatility"] = pd.to_numeric(df["volatility"], errors="coerce")
    df = df.dropna(subset=["volatility", "score"])

    if len(df) == 0:
        return None

    if len(df) >= 5:
        df = df[df["volatility"] < df["volatility"].quantile(0.8)]

    if len(df) == 0:
        return None

    df = df.sort_values("score", ascending=False)

    # Solo retornar BUYs para el portafolio
    df_buy = df[df["signal"] == "BUY"]
    if len(df_buy) >= 2:
        return df_buy
    return df  # fallback si no hay suficientes BUYs

def markowitz_portfolio(tickers):
    from scipy.optimize import minimize
    prices = yf.download(tickers, period="1y", auto_adjust=True, progress=False)['Close']
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.droplevel(1)
    returns = prices.pct_change().dropna()
    mean = returns.mean().values
    cov = returns.cov().values
    n = len(tickers)

    def neg_sharpe(w):
        port_return = np.dot(w, mean) * 252
        port_vol = np.sqrt(w @ cov @ w * 252)
        return -(port_return / (port_vol + 1e-9))

    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0.05, 0.4)] * n
    w0 = np.ones(n) / n
    result = minimize(neg_sharpe, w0, bounds=bounds, constraints=constraints)
    weights = result.x if result.success else w0
    return pd.Series(weights, index=tickers)

# ----------------------------
# NUEVO: Ventana gráfica del portafolio
# ----------------------------
def show_portfolio_window(portfolio_data, metrics, investment, horizon_days, pvs):
    """
    Muestra una ventana visual con:
    - Panel izquierdo: portafolio sugerido con pesos y retornos
    - Panel derecho superior: gráfico de valor del portafolio en backtest
    - Panel derecho inferior: barras de score RL por ticker
    """
    fig = plt.figure(figsize=(16, 9), facecolor='#0d1117')
    fig.canvas.manager.set_window_title('RL Trader — Portafolio Sugerido')

    gs = gridspec.GridSpec(2, 2, figure=fig,
                           left=0.04, right=0.97,
                           top=0.93, bottom=0.08,
                           wspace=0.35, hspace=0.45)

    ax_portfolio = fig.add_subplot(gs[:, 0])   # columna izquierda completa
    ax_backtest  = fig.add_subplot(gs[0, 1])   # arriba derecha
    ax_scores    = fig.add_subplot(gs[1, 1])   # abajo derecha

    # Colores
    BG       = '#0d1117'
    CARD_BG  = '#161b22'
    GREEN    = '#3fb950'
    RED      = '#f85149'
    BLUE     = '#58a6ff'
    YELLOW   = '#e3b341'
    TEXT     = '#c9d1d9'
    MUTED    = '#8b949e'
    ACCENT   = '#1f6feb'

    for ax in [ax_portfolio, ax_backtest, ax_scores]:
        ax.set_facecolor(CARD_BG)
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')

    # ─── Panel izquierdo: tarjetas del portafolio ───
    ax_portfolio.set_xlim(0, 10)
    ax_portfolio.set_ylim(0, 10)
    ax_portfolio.axis('off')

    total_return = portfolio_data['total_return_pct']
    total_value  = portfolio_data['total_expected']
    color_total  = GREEN if total_return >= 0 else RED

    # Título
    ax_portfolio.text(5, 9.6, 'PORTAFOLIO SUGERIDO', ha='center', va='top',
                      fontsize=14, fontweight='bold', color=TEXT,
                      fontfamily='monospace')
    ax_portfolio.text(5, 9.2,
                      f"Inversión: ${investment:,.0f}  ·  Horizonte: {horizon_days} días",
                      ha='center', va='top', fontsize=9, color=MUTED)

    # Caja resumen total
    rect = FancyBboxPatch((0.3, 8.35), 9.4, 0.7,
                           boxstyle="round,pad=0.1",
                           facecolor=ACCENT, edgecolor='none', alpha=0.25)
    ax_portfolio.add_patch(rect)
    ax_portfolio.text(5, 8.85, f"Valor esperado total:  ${total_value:,.2f}",
                      ha='center', va='center', fontsize=11, color=TEXT, fontweight='bold')
    ax_portfolio.text(5, 8.5, f"Retorno:  {total_return:+.2f}%  en {horizon_days} días",
                      ha='center', va='center', fontsize=10, color=color_total, fontweight='bold')

    # Tarjetas por ticker
    items = portfolio_data['items']
    card_h = 1.45
    card_top = 8.1

    for i, item in enumerate(items):
        y_top = card_top - i * (card_h + 0.15)
        sig_color = GREEN if item['signal'] == 'BUY' else (RED if item['signal'] == 'SELL' else YELLOW)

        rect = FancyBboxPatch((0.3, y_top - card_h), 9.4, card_h,
                               boxstyle="round,pad=0.08",
                               facecolor='#21262d', edgecolor='#30363d', linewidth=1)
        ax_portfolio.add_patch(rect)

        # Ticker + señal
        ax_portfolio.text(0.7, y_top - 0.25, item['ticker'],
                          fontsize=13, fontweight='bold', color=TEXT, va='top')
        ax_portfolio.text(9.6, y_top - 0.3, item['signal'],
                          fontsize=9, fontweight='bold', color=sig_color, va='top', ha='right')

        # Barra de peso
        bar_x, bar_y, bar_w = 0.7, y_top - 0.65, 8.6
        ax_portfolio.add_patch(FancyBboxPatch((bar_x, bar_y), bar_w, 0.18,
                                               boxstyle="round,pad=0.02",
                                               facecolor='#30363d', edgecolor='none'))
        ax_portfolio.add_patch(FancyBboxPatch((bar_x, bar_y), bar_w * item['weight'], 0.18,
                                               boxstyle="round,pad=0.02",
                                               facecolor=ACCENT, edgecolor='none'))
        ax_portfolio.text(bar_x + bar_w * item['weight'] + 0.15, bar_y + 0.09,
                          f"{item['weight']*100:.1f}%",
                          fontsize=8, color=BLUE, va='center')

        # Datos
        exp_color = GREEN if item['exp_pct'] >= 0 else RED
        col1 = f"Precio:    ${item['price']:>8.2f}"
        col2 = f"Capital:  ${item['allocated']:>8,.0f}"
        col3 = f"Retorno: {item['exp_pct']:>+7.2f}%"
        col4 = f"Score:      {item['score']:>6.3f}"

        ax_portfolio.text(0.7, y_top - 0.95, col1, fontsize=8, color=MUTED, va='top', fontfamily='monospace')
        ax_portfolio.text(5.1, y_top - 0.95, col2, fontsize=8, color=MUTED, va='top', fontfamily='monospace')
        ax_portfolio.text(0.7, y_top - 1.25, col3, fontsize=8, color=exp_color, va='top', fontfamily='monospace')
        ax_portfolio.text(5.1, y_top - 1.25, col4, fontsize=8, color=MUTED, va='top', fontfamily='monospace')

    ax_portfolio.text(5, 0.15,
                      "⚠  Estimado basado en retornos históricos. No garantiza rendimiento futuro.",
                      ha='center', va='bottom', fontsize=7, color=MUTED, style='italic')

    # ─── Panel derecho superior: backtest PV ───
    ax_backtest.set_title('Backtest — Valor del Portafolio (SPY test set)',
                          color=TEXT, fontsize=9, pad=8)
    ax_backtest.tick_params(colors=MUTED, labelsize=7)
    ax_backtest.xaxis.label.set_color(MUTED)
    ax_backtest.yaxis.label.set_color(MUTED)

    if pvs is not None and len(pvs) > 1:
        pv_color = GREEN if pvs[-1] >= pvs[0] else RED
        ax_backtest.plot(pvs, color=pv_color, linewidth=1.5, alpha=0.9)
        ax_backtest.axhline(pvs[0], color=MUTED, linewidth=0.8, linestyle='--', alpha=0.5)
        ax_backtest.fill_between(range(len(pvs)), pvs[0], pvs, alpha=0.15, color=pv_color)

    ax_backtest.text(0.02, 0.95,
                     f"Sharpe: {metrics.get('sharpe', 0):.2f}  |  "
                     f"Max DD: {metrics.get('max_drawdown', 0)*100:.1f}%  |  "
                     f"Acc: {metrics.get('directional_acc', 0)*100:.1f}%",
                     transform=ax_backtest.transAxes,
                     fontsize=7.5, color=MUTED, va='top')

    ax_backtest.set_xlabel('Días', fontsize=8)
    ax_backtest.set_ylabel('Valor ($)', fontsize=8)

    # ─── Panel derecho inferior: scores RL ───
    ax_scores.set_title('Score RL por Ticker (señal del modelo)',
                        color=TEXT, fontsize=9, pad=8)
    ax_scores.tick_params(colors=MUTED, labelsize=7)

    tickers_list = [item['ticker'] for item in items]
    scores_list  = [item['score'] for item in items]
    bar_colors   = [GREEN if s > ACTION_THRESHOLD else (RED if s < -ACTION_THRESHOLD else YELLOW)
                    for s in scores_list]

    bars = ax_scores.bar(tickers_list, scores_list, color=bar_colors, alpha=0.85, width=0.6)
    ax_scores.axhline(ACTION_THRESHOLD,  color=GREEN, linewidth=0.8, linestyle='--', alpha=0.5)
    ax_scores.axhline(-ACTION_THRESHOLD, color=RED,   linewidth=0.8, linestyle='--', alpha=0.5)
    ax_scores.axhline(0, color=MUTED, linewidth=0.6, alpha=0.4)

    for bar, val in zip(bars, scores_list):
        ax_scores.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=7, color=TEXT)

    ax_scores.set_ylabel('Score', fontsize=8, color=MUTED)
    ax_scores.yaxis.label.set_color(MUTED)

    legend_patches = [
        mpatches.Patch(color=GREEN,  label='BUY'),
        mpatches.Patch(color=RED,    label='SELL'),
        mpatches.Patch(color=YELLOW, label='HOLD'),
    ]
    ax_scores.legend(handles=legend_patches, fontsize=7, facecolor=CARD_BG,
                     edgecolor='#30363d', labelcolor=TEXT)

    # Título global
    fig.text(0.5, 0.97, '📈  RL TRADER  —  Análisis de Portafolio',
             ha='center', va='top', fontsize=15, fontweight='bold',
             color=TEXT, fontfamily='monospace')

    plt.show()

# ----------------------------
# Función principal de portafolio
# ----------------------------
def show_top_opportunities(model, metrics=None, pvs=None, investment=10000, horizon_days=30):
    print("\nAnalizando mercado...")
    df = analyze_market(model)
    if df is None:
        print("No se pudieron analizar acciones")
        return

    top4 = df.head(4)
    tickers = top4['ticker'].tolist()

    print("Calculando pesos Markowitz...")
    try:
        weights = markowitz_portfolio(tickers)
    except Exception as e:
        print(f"Markowitz falló ({e}), usando pesos iguales")
        weights = pd.Series([0.25]*4, index=tickers)

    try:
        prices_hist = yf.download(tickers, period="1y", auto_adjust=True, progress=False)['Close']
        if isinstance(prices_hist.columns, pd.MultiIndex):
            prices_hist.columns = prices_hist.columns.droplevel(1)
        daily_returns = prices_hist.pct_change().dropna()
    except Exception as e:
        print(f"Error descargando histórico: {e}")
        daily_returns = None

    # Construir datos para la ventana
    items = []
    total_expected = 0

    for ticker in tickers:
        weight   = float(weights.get(ticker, 1/len(tickers)))
        allocated = investment * weight
        signal   = top4[top4['ticker'] == ticker]['signal'].values[0]
        score    = float(top4[top4['ticker'] == ticker]['score'].values[0])
        price    = float(top4[top4['ticker'] == ticker]['price'].values[0])

        if daily_returns is not None and ticker in daily_returns.columns:
            avg_daily = daily_returns[ticker].mean()
            exp_pct = float(((1 + avg_daily) ** horizon_days - 1) * 100)
        else:
            exp_pct = 0.0

        expected_value = allocated * (1 + exp_pct / 100)
        total_expected += expected_value

        items.append({
            'ticker':   ticker,
            'signal':   signal,
            'score':    score,
            'price':    price,
            'weight':   weight,
            'allocated': allocated,
            'exp_pct':  exp_pct,
            'expected_value': expected_value,
        })

    total_pct = (total_expected / investment - 1) * 100

    portfolio_data = {
        'items':             items,
        'total_expected':    total_expected,
        'total_return_pct':  total_pct,
    }

    # Mostrar ventana gráfica
    show_portfolio_window(
        portfolio_data=portfolio_data,
        metrics=metrics or {},
        investment=investment,
        horizon_days=horizon_days,
        pvs=pvs
    )

# ----------------------------
# Main
# ----------------------------
def main_train_and_evaluate(ticker=TICKER):
    """Entrena en un solo ticker (modo rápido/debug)."""
    print("Downloading and processing data...")
    df = download_and_features(ticker, period=HIST_PERIOD, interval=INTERVAL, verbose=True)
    feats = build_feature_matrix(df)
    timestamps = df.index.to_pydatetime()
    split = int(len(feats) * 0.8)
    train_env = TradingEnv(feats[:split], timestamps[:split], window=WINDOW)
    model = ActorCritic(num_features=feats.shape[1]).to(DEVICE)
    print("Training PPO agent (single ticker)...")
    model = train_ppo(train_env, model, total_steps=PPO_STEPS_PER_EPOCH, epochs=PPO_EPOCHS)
    test_env = TradingEnv(feats[split:], timestamps[split:], window=WINDOW)
    metrics, pvs, prices, actions = backtest_agent(test_env, model)
    print("Evaluation metrics on test period:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "ppo_final.pt"))
    return model, metrics, pvs, prices, actions

# ----------------------------
# Live agent
# ----------------------------
def run_live_agent(model, ticker=TICKER, interval=INTERVAL, hist_period=HIST_PERIOD,
                   window=WINDOW, update_every_sec=30):
    optimizer_actor = optim.Adam([p for n,p in model.named_parameters() if 'critic' not in n], lr=ACTOR_LR)
    optimizer_critic = optim.Adam(model.parameters(), lr=CRITIC_LR)
    live_buffer = RolloutBuffer()

    df_live = download_and_features(ticker, period=hist_period, interval=interval)
    feats = build_feature_matrix(df_live)
    times = df_live.index.to_pydatetime()
    env = TradingEnv(feats, times, window=window)
    obs = env._get_obs()

    plt.ion()
    fig, ax = plt.subplots(figsize=(12,6), facecolor='#0d1117')
    ax.set_facecolor('#161b22')
    line_p, = ax.plot([], [], label=f'Precio {ticker}', color='#58a6ff')
    scatter_pred, = ax.plot([], [], 'o', label='Acción', color='red', alpha=0.6)
    txt_info     = ax.text(0.01, 0.95, "", transform=ax.transAxes, color='#c9d1d9', fontsize=8)
    txt_decision = ax.text(0.01, 0.90, "", transform=ax.transAxes, fontsize=11,
                           weight='bold', color='#3fb950')
    ax.legend(loc='upper left', facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9')
    ax.set_title(f'Live Trading: {ticker}', color='#c9d1d9')
    ax.tick_params(colors='#8b949e')

    step_count = 0
    while True:
        ob_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            mean, std, value = model(ob_tensor)
            action = float(mean.cpu().numpy().ravel()[0])
            logp = gaussian_log_prob(mean, std, torch.tensor(action, dtype=torch.float32).unsqueeze(0).to(DEVICE))
            logp_detached = logp.cpu().numpy().ravel()
            val_detached = value.cpu().numpy().ravel()

        if action > ACTION_THRESHOLD:
            decision = f"BUY ({action:.3f})"
            color_dot = '#3fb950'
        elif action < -ACTION_THRESHOLD:
            decision = f"SELL ({action:.3f})"
            color_dot = '#f85149'
        else:
            decision = f"HOLD ({action:.3f})"
            color_dot = '#e3b341'

        next_obs, reward, done, info = env.step(action)
        live_buffer.add(obs, np.array([action]), logp_detached, reward, done, val_detached)
        obs = next_obs if next_obs is not None else env.reset()
        step_count += 1

        if step_count >= RL_LIVE_UPDATE_STEPS:
            ppo_update_from_buffer(model, optimizer_actor, optimizer_critic, live_buffer)
            step_count = 0
            df_live = download_and_features(ticker, period=hist_period, interval=interval)
            env.X = build_feature_matrix(df_live)
            env.timestamps = df_live.index.to_pydatetime()
            env.idx = len(env.X) - 1
            obs = env._get_obs()

        pvs_hist   = env.history['pv']
        prices_hist = env.history['prices']
        times_local = [env.timestamps[env.window + i] for i in range(len(prices_hist))]

        line_p.set_data(times_local, prices_hist)
        scatter_pred.set_data(times_local, prices_hist)
        scatter_pred.set_color(color_dot)
        ax.relim(); ax.autoscale_view()
        txt_info.set_text(f"PV: {env.portfolio_value:.2f} | Reward: {reward:.4f} | Steps: {len(prices_hist)}")
        txt_decision.set_text(f"Decision: {decision}")
        fig.autofmt_xdate()
        plt.pause(0.01)
        time.sleep(update_every_sec)

        if done:
            print("Simulación Live terminada.")
            break

# ----------------------------
# Entry point
# ----------------------------
if __name__ == "__main__":
    # Entrenamiento multi-ticker → mejor generalización
    model, metrics, pvs, prices, actions, trained_on = train_multi_ticker(TRAINING_TICKERS)
    print(f"\nDone. Entrenado en: {', '.join(trained_on)}")
    print(f"Checkpoints en: {CHECKPOINT_DIR}")

    # Mostrar portafolio en ventana gráfica
    show_top_opportunities(model, metrics=metrics, pvs=pvs, investment=10000, horizon_days=30)

    # Descomentar para live trading:
    # run_live_agent(model, ticker=TICKER, hist_period=HIST_PERIOD, interval=INTERVAL, window=WINDOW, update_every_sec=2)