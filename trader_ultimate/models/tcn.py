"""
models/tcn.py — Temporal Convolutional Network (TCN)
=====================================================
El TCN usa convoluciones causales dilatadas para capturar
patrones temporales locales de forma eficiente.

Ventajas sobre LSTM:
  - Campo receptivo exponencial sin vanishing gradient
  - Paralelizable (no secuencial como LSTM)
  - Más rápido en CPU → ideal para live updates

Arquitectura:
  Input (batch, seq, features)
     ↓  permute → (batch, features, seq)
  [ResidualBlock × N] con dilataciones 1, 2, 4, 8 ...
     ↓  último timestep
  Clasificador
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from config import TCN_CHANNELS, TCN_KERNEL_SIZE, TCN_DROPOUT, DEVICE


# ════════════════════════════════════════════════════════
# Bloque residual causal dilatado
# ════════════════════════════════════════════════════════

class CausalConv1d(nn.Module):
    """
    Convolución 1D causal: no usa información del futuro.
    Implementada con padding asimétrico (solo al inicio).
    """
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.padding, dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Recortar el padding del futuro
        out = self.conv(x)
        return out[:, :, :-self.padding] if self.padding > 0 else out


class TCNResidualBlock(nn.Module):
    """
    Bloque residual TCN con dos convoluciones causales dilatadas.
    Incluye weight norm, activación ReLU y dropout.
    """
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, dilation: int,
                 dropout: float = TCN_DROPOUT):
        super().__init__()

        self.conv1 = nn.utils.weight_norm(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation))
        self.conv2 = nn.utils.weight_norm(
            CausalConv1d(out_channels, out_channels, kernel_size, dilation))

        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.bn1     = nn.BatchNorm1d(out_channels)
        self.bn2     = nn.BatchNorm1d(out_channels)

        # Proyección del skip si los canales no coinciden
        self.skip = (nn.Conv1d(in_channels, out_channels, 1)
                     if in_channels != out_channels else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.dropout(h)
        h = self.relu(self.bn2(self.conv2(h)))
        h = self.dropout(h)
        return self.relu(h + self.skip(x))


# ════════════════════════════════════════════════════════
# TCN completo
# ════════════════════════════════════════════════════════

class TCN(nn.Module):
    """
    TCN para clasificación de señales de trading (3 clases).

    Usa dilataciones exponenciales: 1, 2, 4, 8, ...
    El campo receptivo total = kernel_size × (2^num_layers - 1)
    Con kernel=3 y 4 bloques: receptor = 3 × 15 = 45 timesteps
    """

    def __init__(self, num_features: int, num_classes: int = 3,
                 channels: list[int] = TCN_CHANNELS,
                 kernel_size: int = TCN_KERNEL_SIZE,
                 dropout: float = TCN_DROPOUT):
        super().__init__()

        layers   = []
        in_ch    = num_features
        for i, out_ch in enumerate(channels):
            dilation = 2 ** i
            layers.append(TCNResidualBlock(in_ch, out_ch, kernel_size, dilation, dropout))
            in_ch = out_ch

        self.network = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Sequential(
            nn.Linear(channels[-1], channels[-1] // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1] // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq, features)
        Retorna logits: (batch, num_classes)
        """
        # TCN espera (batch, channels, seq)
        x = x.permute(0, 2, 1)
        h = self.network(x)             # (batch, last_channel, seq)
        last = h[:, :, -1]             # último timestep → (batch, last_channel)
        last = self.dropout(last)
        return self.head(last)

    @torch.no_grad()
    def predict_proba(self, x_window: np.ndarray) -> np.ndarray:
        """
        Predice probabilidades para una ventana numpy (window, features).
        Retorna array (3,): [prob_SELL, prob_HOLD, prob_BUY]
        """
        self.eval()
        x = x_window.copy().astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        mean = x.mean(axis=0, keepdims=True)
        std  = x.std(axis=0,  keepdims=True) + 1e-9
        x    = (x - mean) / std
        x    = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        t     = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        logits = self.forward(t)
        probs  = F.softmax(logits, dim=-1).cpu().numpy()[0]
        return probs


# ════════════════════════════════════════════════════════
# Entrenamiento
# ════════════════════════════════════════════════════════

def train_tcn(X_train: np.ndarray, y_train: np.ndarray,
              X_test: np.ndarray,  y_test: np.ndarray,
              num_features: int) -> tuple["TCN", dict]:
    """
    Entrena el TCN. Más rápido que el TFT — bueno para iteración rápida.
    """
    import os
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from sklearn.metrics import f1_score
    from data.dataset import MarketDataset
    from config import (TCN_EPOCHS, TCN_BATCH_SIZE, TCN_LR,
                        EARLY_STOP_PATIENCE, CHECKPOINT_DIR, WINDOW)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    train_ds = MarketDataset(X_train, y_train, window=WINDOW)
    test_ds  = MarketDataset(X_test,  y_test,  window=WINDOW)

    sample_weights = train_ds.get_sample_weights()
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_dl = DataLoader(train_ds, batch_size=TCN_BATCH_SIZE,
                          sampler=sampler, num_workers=0, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=TCN_BATCH_SIZE,
                          shuffle=False, num_workers=0)

    model     = TCN(num_features=num_features).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TCN_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=TCN_LR, epochs=TCN_EPOCHS,
        steps_per_epoch=len(train_dl),
    )

    best_f1, best_state = 0.0, None
    patience_counter    = 0

    print(f"\n  [TCN] Entrenando {TCN_EPOCHS} épocas...")

    for epoch in range(TCN_EPOCHS):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        model.eval()
        preds_all, labels_all = [], []
        with torch.no_grad():
            for xb, yb in test_dl:
                preds_all.extend(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
                labels_all.extend(yb.numpy())

        f1  = f1_score(labels_all, preds_all, average="macro", zero_division=0)
        acc = np.mean(np.array(preds_all) == np.array(labels_all))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  [TCN] Epoch {epoch+1:3d}/{TCN_EPOCHS} | F1: {f1:.4f} | Acc: {acc:.4f}")

        if f1 > best_f1:
            best_f1    = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            torch.save(best_state, os.path.join(CHECKPOINT_DIR, "tcn_best.pt"))
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  [TCN] Early stop en época {epoch+1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    preds_all  = np.array(preds_all)
    labels_all = np.array(labels_all)
    f1_macro   = f1_score(labels_all, preds_all, average="macro", zero_division=0)
    per_class  = f1_score(labels_all, preds_all, average=None,    zero_division=0)
    acc        = float(np.mean(preds_all == labels_all))

    metrics = {
        "tcn_f1":       f1_macro,
        "tcn_accuracy": acc,
        "tcn_sell_f1":  float(per_class[0]) if len(per_class) > 0 else 0,
        "tcn_hold_f1":  float(per_class[1]) if len(per_class) > 1 else 0,
        "tcn_buy_f1":   float(per_class[2]) if len(per_class) > 2 else 0,
    }
    print(f"  [TCN] F1={f1_macro:.4f} | Acc={acc:.4f}")
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "tcn_final.pt"))
    return model, metrics
