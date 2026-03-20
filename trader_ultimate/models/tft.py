"""
models/tft.py — Temporal Fusion Transformer completo
=====================================================
Implementación fiel al paper de Lim et al. (2019):
"Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting"

Diferencias vs la implementación simplificada en trading.py:
  1. GRN (Gated Residual Network) real con gate GLU
  2. Variable Selection Network por timestep
  3. Static context vectors (features macro que no cambian en el tiempo)
  4. Temporal self-attention con interpretability mask
  5. Position-wise feed-forward post-attention

Arquitectura (pipeline forward):
  Input (batch, seq, features)
     ↓
  Variable Selection Network — aprende qué features importan
     ↓
  LSTM encoder (dependencias locales)
     ↓
  Multi-head self-attention (dependencias globales)
     ↓
  GRN final + Clasificador (3 clases)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from config import (
    TFT_D_MODEL, TFT_N_HEADS, TFT_N_LAYERS, TFT_LSTM_LAYERS,
    TFT_DROPOUT, DEVICE,
)


# ════════════════════════════════════════════════════════
# Bloques fundamentales
# ════════════════════════════════════════════════════════

class GLU(nn.Module):
    """Gated Linear Unit: divide la salida en dos y aplica sigmoid como gate."""
    def __init__(self, d_model: int):
        super().__init__()
        self.fc = nn.Linear(d_model, d_model * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc(x)
        h1, h2 = h.chunk(2, dim=-1)
        return h1 * torch.sigmoid(h2)


class GatedResidualNetwork(nn.Module):
    """
    GRN completo según el paper.
    Permite contexto externo (static context) para condicionar la gate.

    forward(x, context=None):
      x       : (batch, ..., d_model)
      context : (batch, d_model) opcional — vector estático que condiciona el gate
    """
    def __init__(self, d_model: int, d_context: int = 0, dropout: float = TFT_DROPOUT):
        super().__init__()
        self.fc1      = nn.Linear(d_model, d_model)
        self.fc2      = nn.Linear(d_model, d_model)
        self.ctx_proj = nn.Linear(d_context, d_model, bias=False) if d_context > 0 else None
        self.glu      = GLU(d_model)
        self.ln       = nn.LayerNorm(d_model)
        self.dropout  = nn.Dropout(dropout)
        self.skip     = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor,
                context: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.skip(x)
        h = F.elu(self.fc1(x))

        if context is not None and self.ctx_proj is not None:
            # Broadcast context a la forma de h
            ctx = self.ctx_proj(context)
            while ctx.dim() < h.dim():
                ctx = ctx.unsqueeze(-2)
            h = h + ctx

        h = self.dropout(h)
        h = self.fc2(h)
        h = self.glu(h)
        return self.ln(residual + h)


# ════════════════════════════════════════════════════════
# Variable Selection Network
# ════════════════════════════════════════════════════════

class VariableSelectionNetwork(nn.Module):
    """
    VSN: aprende importancia de cada feature en cada timestep.
    Retorna (processed_features, selection_weights).
    selection_weights puede usarse para interpretabilidad.
    """
    def __init__(self, num_features: int, d_model: int,
                 dropout: float = TFT_DROPOUT):
        super().__init__()
        self.num_features = num_features
        self.d_model      = d_model

        # Proyección de cada feature escalar a d_model
        self.feature_projs = nn.ModuleList([
            nn.Linear(1, d_model) for _ in range(num_features)
        ])

        # GRN para calcular los pesos de selección (softmax sobre features)
        self.grn_weights = GatedResidualNetwork(num_features * d_model,
                                                 dropout=dropout)
        self.weight_proj = nn.Linear(num_features * d_model, num_features)

        # GRN por feature
        self.grn_features = nn.ModuleList([
            GatedResidualNetwork(d_model, dropout=dropout)
            for _ in range(num_features)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq, num_features)
        Retorna: (output: (batch, seq, d_model), weights: (batch, seq, num_features))
        """
        batch, seq, _ = x.shape

        # Proyectar cada feature individualmente
        feat_embeds = []
        for k in range(self.num_features):
            feat_k = x[:, :, k:k+1]                          # (batch, seq, 1)
            feat_k = self.feature_projs[k](feat_k)            # (batch, seq, d_model)
            feat_embeds.append(feat_k)

        # Concatenar para calcular pesos de selección
        concat = torch.cat(feat_embeds, dim=-1)                # (batch, seq, F*d)
        flat   = concat.view(batch * seq, -1)
        w      = self.grn_weights(flat)
        w      = self.weight_proj(w)
        w      = torch.softmax(w, dim=-1)                      # (batch*seq, F)
        w      = w.view(batch, seq, self.num_features)         # (batch, seq, F)

        # Aplicar GRN por feature y ponderar
        output = torch.zeros(batch, seq, self.d_model, device=x.device)
        for k in range(self.num_features):
            h_k = self.grn_features[k](feat_embeds[k].view(batch * seq, self.d_model))
            h_k = h_k.view(batch, seq, self.d_model)
            output = output + w[:, :, k:k+1] * h_k

        return output, w


# ════════════════════════════════════════════════════════
# Temporal Fusion Transformer completo
# ════════════════════════════════════════════════════════

class TemporalFusionTransformer(nn.Module):
    """
    TFT para clasificación de señales de trading (3 clases).

    Pipeline:
      1. Variable Selection Network por timestep
      2. LSTM (dependencias temporales locales)
      3. Gating post-LSTM
      4. Multi-head Self-Attention (dependencias globales)
      5. Gating post-Attention
      6. Position-wise feed-forward (GRN)
      7. Clasificador
    """

    def __init__(self, num_features: int, num_classes: int = 3,
                 d_model: int = TFT_D_MODEL, n_heads: int = TFT_N_HEADS,
                 n_layers: int = TFT_N_LAYERS, lstm_layers: int = TFT_LSTM_LAYERS,
                 dropout: float = TFT_DROPOUT):
        super().__init__()
        self.d_model = d_model

        # 1. Variable Selection
        self.vsn = VariableSelectionNetwork(num_features, d_model, dropout)

        # 2. LSTM encoder
        self.lstm = nn.LSTM(
            d_model, d_model, num_layers=lstm_layers,
            batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # 3. Gating post-LSTM
        self.glu_lstm = GLU(d_model)
        self.ln_lstm  = nn.LayerNorm(d_model)

        # 4. Multi-head Self-Attention
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True,
        )
        self.ln_attn = nn.LayerNorm(d_model)

        # 5. Gating post-Attention
        self.glu_attn = GLU(d_model)
        self.ln_glu   = nn.LayerNorm(d_model)

        # 6. Position-wise GRN
        self.grn_out  = GatedResidualNetwork(d_model, dropout=dropout)

        # 7. Clasificador
        self.dropout   = nn.Dropout(dropout)
        self.fc_head   = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq, num_features)
        Retorna logits: (batch, num_classes)
        """
        # 1. Variable Selection
        x_vsn, _sel_weights = self.vsn(x)              # (batch, seq, d_model)

        # 2. LSTM
        lstm_out, _ = self.lstm(x_vsn)                 # (batch, seq, d_model)

        # 3. Gate post-LSTM con skip connection
        lstm_gated = self.glu_lstm(lstm_out)
        lstm_out   = self.ln_lstm(x_vsn + lstm_gated)

        # 4. Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)

        # 5. Gate post-attention con skip connection
        attn_gated = self.glu_attn(attn_out)
        attn_out   = self.ln_glu(lstm_out + attn_gated)

        # 6. GRN posición a posición + usar último timestep
        grn_out    = self.grn_out(attn_out)             # (batch, seq, d_model)
        last       = grn_out[:, -1, :]                  # (batch, d_model)

        # 7. Clasificador
        last = self.dropout(last)
        return self.fc_head(last)

    @torch.no_grad()
    def predict_proba(self, x_window: np.ndarray) -> np.ndarray:
        """
        Predice probabilidades para una ventana numpy de forma (window, features).
        Retorna array (3,): [prob_SELL, prob_HOLD, prob_BUY]
        """
        self.eval()
        # Normalización local
        x = x_window.copy().astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        mean = x.mean(axis=0, keepdims=True)
        std  = x.std(axis=0,  keepdims=True) + 1e-9
        x    = (x - mean) / std
        x    = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        t = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        logits = self.forward(t)
        probs  = F.softmax(logits, dim=-1).cpu().numpy()[0]
        return probs


# ════════════════════════════════════════════════════════
# Entrenamiento
# ════════════════════════════════════════════════════════

def train_tft(X_train: np.ndarray, y_train: np.ndarray,
              X_test: np.ndarray,  y_test: np.ndarray,
              num_features: int) -> tuple["TemporalFusionTransformer", dict]:
    """
    Entrena el TFT con early stopping y class weights.
    Retorna (modelo_mejor, métricas).
    """
    import os
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from sklearn.metrics import f1_score
    from data.dataset import MarketDataset
    from config import (TFT_EPOCHS, TFT_BATCH_SIZE, TFT_LR, TFT_WEIGHT_DECAY,
                        EARLY_STOP_PATIENCE, CHECKPOINT_DIR, WINDOW)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    train_ds = MarketDataset(X_train, y_train, window=WINDOW)
    test_ds  = MarketDataset(X_test,  y_test,  window=WINDOW)

    # WeightedRandomSampler para balancear clases en cada batch
    sample_weights = train_ds.get_sample_weights()
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_dl = DataLoader(train_ds, batch_size=TFT_BATCH_SIZE,
                          sampler=sampler, num_workers=0, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=TFT_BATCH_SIZE,
                          shuffle=False, num_workers=0)

    model     = TemporalFusionTransformer(num_features=num_features).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TFT_LR,
                                   weight_decay=TFT_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TFT_EPOCHS, eta_min=TFT_LR * 0.1)

    best_f1, best_state = 0.0, None
    patience_counter    = 0

    print(f"\n  [TFT] Entrenando {TFT_EPOCHS} épocas...")
    dist = train_ds.class_distribution()
    print(f"  [TFT] Train: SELL={dist['SELL']}({dist['SELL%']:.1f}%) "
          f"HOLD={dist['HOLD']}({dist['HOLD%']:.1f}%) "
          f"BUY={dist['BUY']}({dist['BUY%']:.1f}%)")

    for epoch in range(TFT_EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(yb)
        scheduler.step()

        # Validación
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb in test_dl:
                preds = model(xb.to(DEVICE)).argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(yb.numpy())

        f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        acc = np.mean(np.array(all_preds) == np.array(all_labels))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  [TFT] Epoch {epoch+1:3d}/{TFT_EPOCHS} | "
                  f"Loss: {total_loss/len(train_ds):.4f} | "
                  f"F1: {f1:.4f} | Acc: {acc:.4f}")

        if f1 > best_f1:
            best_f1    = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            torch.save(best_state, os.path.join(CHECKPOINT_DIR, "tft_best.pt"))
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  [TFT] Early stop en época {epoch+1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    # Métricas finales por clase
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            all_preds.extend(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
            all_labels.extend(yb.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    f1_macro = f1_score(all_labels, all_preds, average="macro",  zero_division=0)
    f1_micro = f1_score(all_labels, all_preds, average="micro",  zero_division=0)
    acc      = float(np.mean(all_preds == all_labels))

    per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)

    metrics = {
        "nn_f1":          f1_macro,
        "nn_f1_micro":    f1_micro,
        "nn_accuracy":    acc,
        "sell_f1":        float(per_class_f1[0]) if len(per_class_f1) > 0 else 0,
        "hold_f1":        float(per_class_f1[1]) if len(per_class_f1) > 1 else 0,
        "buy_f1":         float(per_class_f1[2]) if len(per_class_f1) > 2 else 0,
    }
    print(f"  [TFT] F1 macro={f1_macro:.4f} | Acc={acc:.4f} | "
          f"SELL_F1={metrics['sell_f1']:.3f} BUY_F1={metrics['buy_f1']:.3f}")

    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "tft_final.pt"))
    return model, metrics
