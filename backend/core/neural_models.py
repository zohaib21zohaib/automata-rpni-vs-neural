"""PyTorch neural sequence classifiers (Vanilla RNN, LSTM, Transformer Encoder) for binary DFA languages."""

from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

PAD_ID = 0
ZERO_ID = 1
ONE_ID = 2
BOS_ID = 3
VOCAB_SIZE = 4


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encode_string(s: str) -> List[int]:
    """Encode binary string with leading BOS token so empty string has length 1."""
    return [BOS_ID] + [ZERO_ID if ch == "0" else ONE_ID for ch in s]


def encode_dataset_tensors(
    dataset: List[Tuple[str, int]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized encoding of (string, label) pairs into padded (x, lengths, y) tensors."""
    n = len(dataset)
    if n == 0:
        return (
            torch.zeros((0, 1), dtype=torch.long, device=device),
            torch.zeros((0,), dtype=torch.long, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
        )
    lengths_np = np.array([len(s) + 1 for s, _ in dataset], dtype=np.int64)
    max_len = int(lengths_np.max())
    x_np = np.zeros((n, max_len), dtype=np.int64)
    x_np[:, 0] = BOS_ID
    for i, (s, _) in enumerate(dataset):
        for j, ch in enumerate(s):
            x_np[i, j + 1] = ZERO_ID if ch == "0" else ONE_ID
    y_np = np.array([float(lbl) for _, lbl in dataset], dtype=np.float32)
    return (
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(lengths_np).to(device),
        torch.from_numpy(y_np).to(device),
    )


def collate_batch(
    batch: List[Tuple[str, int]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a mini-batch of (string, label) pairs into tensors on `device`."""
    return encode_dataset_tensors(batch, device)


class VanillaRNNClassifier(nn.Module):
    """Elman tanh RNN classifier exposing hidden-state trajectories for DFA extraction."""

    def __init__(self, emb_dim: int = 16, hidden_dim: int = 48) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=PAD_ID)
        self.rnn = nn.RNN(emb_dim, hidden_dim, batch_first=True, nonlinearity="tanh")
        self.fc = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.rnn.weight_hh_l0)
        nn.init.xavier_uniform_(self.rnn.weight_ih_l0)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.rnn(emb)
        batch_idx = torch.arange(x.size(0), device=x.device)
        last_h = out[batch_idx, lengths - 1]
        return self.fc(last_h).squeeze(-1)

    @torch.no_grad()
    def get_sequence_hidden_states(
        self, strings: List[str], device: torch.device
    ) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        """
        Return list of (string, hidden_states [L+1, H], step_probs [L+1]) for each string.
        Index 0 corresponds to state after BOS (empty prefix '').
        """
        self.eval()
        results: List[Tuple[str, np.ndarray, np.ndarray]] = []
        batch_size = 128
        for start in range(0, len(strings), batch_size):
            chunk = strings[start : start + batch_size]
            dummy = [(s, 0) for s in chunk]
            x, lengths, _ = collate_batch(dummy, device)
            emb = self.embedding(x)
            out, _ = self.rnn(emb)  # (B, max_len, H)
            probs = torch.sigmoid(self.fc(out).squeeze(-1))  # (B, max_len)
            out_np = out.detach().cpu().numpy()
            probs_np = probs.detach().cpu().numpy()
            lengths_np = lengths.detach().cpu().numpy()
            for idx, s in enumerate(chunk):
                L = int(lengths_np[idx])
                results.append((s, out_np[idx, :L, :], probs_np[idx, :L]))
        return results

    @torch.no_grad()
    def step_hidden_from_vectors(
        self, hidden_vectors: np.ndarray, symbol: str, device: torch.device
    ) -> np.ndarray:
        """Apply one RNN recurrence step from arbitrary hidden vectors (N, H) and binary symbol."""
        self.eval()
        tok_id = ZERO_ID if symbol == "0" else ONE_ID
        n = hidden_vectors.shape[0]
        tok = torch.full((n, 1), tok_id, dtype=torch.long, device=device)
        emb = self.embedding(tok)  # (N, 1, emb_dim)
        h0 = torch.tensor(hidden_vectors, dtype=torch.float32, device=device).unsqueeze(0)
        out, _ = self.rnn(emb, h0)
        return out.squeeze(1).detach().cpu().numpy()

    @torch.no_grad()
    def predict_from_hidden(
        self, hidden_vectors: np.ndarray, device: torch.device
    ) -> np.ndarray:
        """Compute acceptance probabilities directly from hidden-state vectors (N, H)."""
        self.eval()
        h = torch.tensor(hidden_vectors, dtype=torch.float32, device=device)
        probs = torch.sigmoid(self.fc(h).squeeze(-1))
        return probs.detach().cpu().numpy()


class LSTMClassifier(nn.Module):
    """LSTM binary sequence classifier with orthogonal recurrent initialization."""

    def __init__(self, emb_dim: int = 16, hidden_dim: int = 48) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        with torch.no_grad():
            self.lstm.bias_ih_l0[hidden_dim : 2 * hidden_dim].fill_(1.0)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        batch_idx = torch.arange(x.size(0), device=x.device)
        last_h = out[batch_idx, lengths - 1]
        return self.fc(last_h).squeeze(-1)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding tuned for short-to-long binary sequences."""

    def __init__(self, d_model: int, max_len: int = 512, base: float = 256.0) -> None:
        super().__init__()
        self.base = base
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(base) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            d_model = self.pe.size(2)
            device = x.device
            pos = torch.arange(0, seq_len, dtype=torch.float32, device=device).unsqueeze(1)
            div = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
                * (-math.log(self.base) / d_model)
            )
            pe_ext = torch.zeros(1, seq_len, d_model, device=device)
            pe_ext[0, :, 0::2] = torch.sin(pos * div)
            pe_ext[0, :, 1::2] = torch.cos(pos * div)
            return x + pe_ext
        return x + self.pe[:, :seq_len, :]


class TransformerClassifier(nn.Module):
    """Pre-LN Transformer Encoder classifier with matched embedding scale and BOS + mean pooling."""

    def __init__(
        self,
        d_model: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 96,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD_ID)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[PAD_ID].zero_()
        self.scale = math.sqrt(d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=512, base=256.0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model * 2, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pad_mask = x == PAD_ID
        emb = self.pos_enc(self.embedding(x) * self.scale)
        enc = self.norm(self.encoder(emb, src_key_padding_mask=pad_mask))
        valid = (~pad_mask).unsqueeze(-1).float()
        mean_pool = (enc * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        pooled = torch.cat([enc[:, 0, :], mean_pool], dim=-1)
        return self.fc(pooled).squeeze(-1)


def build_model(model_type: str, hidden_dim: int = 48) -> nn.Module:
    key = model_type.lower().strip()
    if key == "rnn":
        return VanillaRNNClassifier(emb_dim=16, hidden_dim=hidden_dim)
    if key == "lstm":
        return LSTMClassifier(emb_dim=16, hidden_dim=hidden_dim)
    if key == "transformer":
        d_model = 32 if hidden_dim <= 40 else (48 if hidden_dim <= 56 else 64)
        return TransformerClassifier(
            d_model=d_model,
            nhead=4,
            num_layers=2,
            dim_feedforward=d_model * 2,
            dropout=0.05,
        )
    raise ValueError(f"Unknown neural model type: {model_type!r}")


@torch.no_grad()
def evaluate_neural_accuracy(
    model: nn.Module, dataset: List[Tuple[str, int]], device: torch.device, batch_size: int = 128
) -> float:
    if not dataset:
        return 0.0
    model.eval()
    x_all, l_all, y_all = encode_dataset_tensors(dataset, device)
    correct = 0
    total = x_all.size(0)
    for i in range(0, total, batch_size):
        l_b = l_all[i : i + batch_size]
        max_b = int(l_b.max().item())
        x_b = x_all[i : i + batch_size, :max_b]
        y_b = y_all[i : i + batch_size]
        logits = model(x_b, l_b)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += int((preds == y_b).sum().item())
    return correct / total if total > 0 else 0.0


def train_and_evaluate_neural(
    model_type: str,
    train_data: List[Tuple[str, int]],
    test_standard: List[Tuple[str, int]],
    test_2x: List[Tuple[str, int]],
    test_5x: List[Tuple[str, int]],
    epochs: int = 35,
    batch_size: int = 64,
    lr: Optional[float] = None,
    hidden_dim: int = 48,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train a PyTorch sequence classifier and evaluate on standard, 2x, and 5x test splits."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    dev = device or get_device()
    prev_threads = torch.get_num_threads()
    adjusted_threads = dev.type == "cpu" and prev_threads != 1
    if adjusted_threads:
        torch.set_num_threads(1)

    try:
        model = build_model(model_type, hidden_dim=hidden_dim).to(dev)
        if lr is None:
            lr = 3e-3 if model_type.lower() == "transformer" else 4e-3

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=lr * 0.1
        )
        criterion = nn.BCEWithLogitsLoss()

        x_tr, l_tr, y_tr = encode_dataset_tensors(train_data, dev)
        n_train = x_tr.size(0)
        if n_train <= 80:
            auto_bs = 16
        elif n_train <= 200:
            auto_bs = 32
        elif n_train <= 600:
            auto_bs = 64
        else:
            auto_bs = 96
        if batch_size == 64:
            eff_bs = min(auto_bs, n_train) if n_train > 0 else batch_size
        else:
            eff_bs = min(batch_size, auto_bs, n_train) if n_train > 0 else batch_size

        loss_history: List[float] = []
        for _epoch in range(epochs):
            model.train()
            perm = torch.randperm(n_train, device=dev)
            epoch_loss = 0.0
            batches = 0
            for i in range(0, n_train, eff_bs):
                idx = perm[i : i + eff_bs]
                l_b = l_tr[idx]
                max_b = int(l_b.max().item())
                x_b = x_tr[idx, :max_b]
                y_b = y_tr[idx]
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_b, l_b)
                loss = criterion(logits, y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                batches += 1
            scheduler.step()
            loss_history.append(round(epoch_loss / max(1, batches), 4))

        acc_train = evaluate_neural_accuracy(model, train_data, dev)
        acc_std = evaluate_neural_accuracy(model, test_standard, dev)
        acc_2x = evaluate_neural_accuracy(model, test_2x, dev)
        acc_5x = evaluate_neural_accuracy(model, test_5x, dev)
    finally:
        if adjusted_threads:
            torch.set_num_threads(prev_threads)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model": model,
        "model_type": model_type,
        "device": str(dev),
        "acc_train": round(acc_train, 4),
        "acc_standard": round(acc_std, 4),
        "acc_2x": round(acc_2x, 4),
        "acc_5x": round(acc_5x, 4),
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "loss_history": loss_history,
        "runtime_ms": round(runtime_ms, 2),
    }
