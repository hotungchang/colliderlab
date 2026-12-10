"""回歸用的小型全連接網路（MLP, multilayer perceptron）。

    MLP      Linear → 激活函數 → (Dropout) → ... → Linear；每層 y = act(Wx + b)
    predict  不算梯度、分批把輸入送進網路，回傳 float64 的預測
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}


class MLP(nn.Module):
    """hidden 是每個隱藏層的寬度，例如 [64] 是 n_in → 64 → n_out；dropout > 0 時每個隱藏層後面加 Dropout。"""

    def __init__(self, n_in: int, hidden: list[int], n_out: int, act: str = "relu", dropout: float = 0.0):
        super().__init__()
        layers = []
        d = n_in  # 上一層的寬度
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(ACTIVATIONS[act]())
            if dropout:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def predict(model: nn.Module, x: np.ndarray, bs: int = 8192) -> np.ndarray:
    """用 model 預測 x（形狀 (N, n_in)）；回傳形狀 (N, n_out) 的 float64 array。"""
    model.eval()
    outputs = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = torch.as_tensor(x[i:i + bs], dtype=torch.float32)
            outputs.append(model(xb).numpy())
    return np.concatenate(outputs).astype(np.float64)
