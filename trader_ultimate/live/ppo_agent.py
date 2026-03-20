"""
live/ppo_agent.py — PPO online para timing y sizing live
=========================================================
El PPO no reemplaza al ensemble supervisado.
Cumple un rol diferente y complementario:

  Ensemble (TFT+TCN+XGB) → señal de DIRECCIÓN (BUY/SELL/HOLD)
  PPO Agent              → CUÁNDO y CUÁNTO ejecutar la señal

El PPO opera sobre los últimos N pasos y aprende si el momento
actual dentro de la señal es bueno para ejecutar (ej: si el
ensemble dice BUY pero el precio lleva 3 días subiendo sin pausa,
el PPO puede recomendar esperar un pullback).

Características:
  - Entrenamiento online: actualiza con cada nuevo día de datos
  - Fine-tuning desde cero con cada nueva observación
  - Action space: [-1, +1] continuo (posición relativa actual)
  - Reward: retorno ajustado por Sharpe acumulado
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque

from config import (
    PPO_LR, PPO_GAMMA, PPO_LAMBDA, PPO_CLIP_EPS,
    PPO_ENTROPY_COEF, PPO_VALUE_COEF, PPO_UPDATE_STEPS,
    PPO_UPDATE_EPOCHS, PPO_MAX_GRAD_NORM,
    INITIAL_BUDGET, TRANSACTION_COST, SLIPPAGE, DEVICE, WINDOW,
)


# ════════════════════════════════════════════════════════
# Actor-Critic para acción continua
# ════════════════════════════════════════════════════════

class ActorCritic(nn.Module):
    """
    Red Actor-Critic compartida.
    Actor: produce media y log_std de la acción (posición continua)
    Critic: estima el valor del estado
    """
    def __init__(self, obs_dim: int, hidden: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.actor_mean    = nn.Linear(hidden, 1)
        self.actor_log_std = nn.Parameter(torch.zeros(1))
        self.critic        = nn.Linear(hidden, 1)

        # Inicialización ortogonal (recomendada para PPO)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h     = self.shared(x)
        mean  = torch.tanh(self.actor_mean(h))
        std   = torch.exp(self.actor_log_std.clamp(-4, 1))
        value = self.critic(h)
        return mean, std, value

    def get_action_and_value(self, x: torch.Tensor,
                              action: torch.Tensor | None = None):
        mean, std, value = self.forward(x)
        dist             = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy  = dist.entropy().sum(-1)
        return action, log_prob, entropy, value.squeeze(-1)


# ════════════════════════════════════════════════════════
# Rollout buffer
# ════════════════════════════════════════════════════════

class RolloutBuffer:
    def __init__(self, max_size: int = PPO_UPDATE_STEPS):
        self.max_size = max_size
        self.clear()

    def clear(self):
        self.obs     = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones   = []
        self.values  = []

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def __len__(self):
        return len(self.rewards)

    def is_full(self) -> bool:
        return len(self.rewards) >= self.max_size

    def compute_returns_advantages(self, last_value: float,
                                    gamma: float = PPO_GAMMA,
                                    lam: float = PPO_LAMBDA) -> tuple:
        """GAE (Generalized Advantage Estimation)."""
        returns    = []
        advantages = []
        gae        = 0.0
        values_ext = self.values + [last_value]

        for t in reversed(range(len(self.rewards))):
            delta = (self.rewards[t] +
                     gamma * values_ext[t+1] * (1 - self.dones[t]) -
                     values_ext[t])
            gae   = delta + gamma * lam * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values_ext[t])

        return (np.array(returns,    dtype=np.float32),
                np.array(advantages, dtype=np.float32))


# ════════════════════════════════════════════════════════
# Entorno de trading para el PPO
# ════════════════════════════════════════════════════════

class LiveTradingEnv:
    """
    Entorno simple para el PPO online.
    Observación: [features_normalizados, posición_actual, pnl_normalizado,
                  señal_ensemble_one_hot × 3]
    """
    def __init__(self, feat_array: np.ndarray, window: int = WINDOW,
                 initial_budget: float = INITIAL_BUDGET):
        self.X              = feat_array
        self.window         = window
        self.initial_budget = initial_budget
        self.reset()

    def reset(self) -> np.ndarray:
        self.idx       = self.window
        self.cash      = self.initial_budget
        self.shares    = 0.0
        self.portfolio = self.initial_budget
        self.prev_pv   = self.initial_budget
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        if self.idx >= len(self.X):
            return np.zeros(self.X.shape[1] + 5, dtype=np.float32)

        window_data = self.X[self.idx - self.window:self.idx].copy()
        window_data = np.nan_to_num(window_data, nan=0.0, posinf=0.0, neginf=0.0)

        mean = window_data.mean(axis=0)
        std  = window_data.std(axis=0) + 1e-9
        last = (self.X[self.idx - 1] - mean) / std
        last = np.nan_to_num(last, nan=0.0, posinf=0.0, neginf=0.0)

        close_idx = 0   # Close es el primer feature
        price     = self.X[self.idx - 1, close_idx]
        pos_norm  = np.clip(self.shares * price / (self.portfolio + 1e-9), -1, 1)
        pnl_norm  = (self.portfolio - self.initial_budget) / (self.initial_budget + 1e-9)

        return np.concatenate([last, [pos_norm, pnl_norm, 0.0, 0.0, 0.0]]).astype(np.float32)

    def step(self, action: float) -> tuple[np.ndarray, float, bool, dict]:
        """
        action: [-1, +1] — proporción del portafolio a mantener en acciones
        """
        if self.idx >= len(self.X) - 1:
            return self._get_obs(), 0.0, True, {}

        close_idx  = 0
        price_now  = float(self.X[self.idx - 1, close_idx])
        price_next = float(self.X[self.idx, close_idx])
        self.idx  += 1

        if price_now <= 0:
            return self._get_obs(), 0.0, False, {}

        # Target position
        target_pos  = float(np.clip(action, -1, 1))
        target_val  = self.portfolio * max(target_pos, 0)   # solo long por ahora
        target_sh   = target_val / (price_now + 1e-9)
        delta_sh    = target_sh - self.shares

        # Costos de transacción
        cost        = abs(delta_sh) * price_now * (TRANSACTION_COST + SLIPPAGE)
        self.shares = target_sh
        self.cash   = self.portfolio - self.shares * price_now - cost

        # Actualizar portfolio
        self.portfolio = self.cash + self.shares * price_next
        pv_ret         = (self.portfolio - self.prev_pv) / (self.prev_pv + 1e-9)
        self.prev_pv   = self.portfolio

        # Reward: retorno ajustado por transacción
        reward = float(pv_ret - cost / (self.portfolio + 1e-9))
        done   = self.idx >= len(self.X) - 1

        return self._get_obs(), reward, done, {"pv": self.portfolio}


# ════════════════════════════════════════════════════════
# PPO update
# ════════════════════════════════════════════════════════

def ppo_update(model: ActorCritic,
               optimizer: optim.Optimizer,
               buffer: RolloutBuffer,
               last_value: float) -> dict:
    """
    Actualización PPO estándar con clipping.
    """
    returns, advantages = buffer.compute_returns_advantages(last_value)

    # Normalizar ventajas
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-9)

    obs_t    = torch.tensor(np.array(buffer.obs),      dtype=torch.float32).to(DEVICE)
    acts_t   = torch.tensor(np.array(buffer.actions),  dtype=torch.float32).to(DEVICE)
    lp_old_t = torch.tensor(np.array(buffer.log_probs),dtype=torch.float32).to(DEVICE)
    ret_t    = torch.tensor(returns,    dtype=torch.float32).to(DEVICE)
    adv_t    = torch.tensor(advantages, dtype=torch.float32).to(DEVICE)

    total_loss_val = 0.0

    for _ in range(PPO_UPDATE_EPOCHS):
        _, log_prob, entropy, value = model.get_action_and_value(obs_t, acts_t)

        ratio       = torch.exp(log_prob - lp_old_t)
        surr1       = ratio * adv_t
        surr2       = torch.clamp(ratio, 1 - PPO_CLIP_EPS, 1 + PPO_CLIP_EPS) * adv_t
        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss  = F.mse_loss(value, ret_t)
        ent_loss    = -entropy.mean()

        loss = policy_loss + PPO_VALUE_COEF * value_loss + PPO_ENTROPY_COEF * ent_loss

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), PPO_MAX_GRAD_NORM)
        optimizer.step()
        total_loss_val += loss.item()

    buffer.clear()
    return {"ppo_loss": total_loss_val / PPO_UPDATE_EPOCHS}


# ════════════════════════════════════════════════════════
# Live Agent — interfaz principal
# ════════════════════════════════════════════════════════

class LivePPOAgent:
    """
    Agente PPO que se actualiza online con cada nuevo día de datos.
    Se inicializa con los features del ticker y la señal del ensemble.
    """

    def __init__(self, obs_dim: int):
        self.model     = ActorCritic(obs_dim).to(DEVICE)
        self.optimizer = optim.Adam(self.model.parameters(), lr=PPO_LR)
        self.buffer    = RolloutBuffer()
        self.step_count = 0
        self._last_obs  = None
        self._last_action = None
        self._last_logp   = None
        self._last_value  = None

    def act(self, obs: np.ndarray) -> tuple[float, float]:
        """
        Retorna (action, value) para una observación.
        action: [-1, +1] → escala de posición
        """
        self.model.eval()
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            action, log_prob, _, value = self.model.get_action_and_value(obs_t)

        a = float(action.cpu().numpy().ravel()[0])
        v = float(value.cpu().numpy().ravel()[0])
        lp = float(log_prob.cpu().numpy().ravel()[0])

        self._last_obs    = obs
        self._last_action = np.array([a])
        self._last_logp   = np.array([lp])
        self._last_value  = np.array([v])

        return a, v

    def observe(self, reward: float, done: bool) -> dict | None:
        """
        Registra la recompensa del último paso.
        Si el buffer está lleno, ejecuta una actualización PPO.
        """
        if self._last_obs is None:
            return None

        self.buffer.add(
            self._last_obs, self._last_action,
            self._last_logp, reward, done, self._last_value,
        )
        self.step_count += 1

        if self.buffer.is_full() or done:
            last_val = 0.0 if done else self._last_value[0]
            metrics  = ppo_update(self.model, self.optimizer, self.buffer, last_val)
            return metrics

        return None

    def save(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        self.model.load_state_dict(torch.load(path, map_location=DEVICE))
