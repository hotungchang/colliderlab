"""分類用的神經網路（PyTorch）。四種，從老師的 notebook 裡的 CNN 到 Particle Flow Network。

    NotebookCNN   老師的 notebook 裡的網路：Conv 32 -> MaxPool -> Linear 8192->64 -> 2（大部分參數在 8192->64 這層）
    TagCNN        4 層 Conv + BatchNorm + ReLU，影像越來越小，最後接全連接層；可以在全連接層前面接噴流整體特徵
    MLP           最硬 10 個粒子用的全連接網路
    PFN           Particle Flow Network：每個粒子先通過同一個小網路 phi，全部加起來，再通過網路 F 分類

PFN 是 score = F( sum_i phi(粒子 i) / 50, 噴流整體特徵 )。
加法和粒子的順序無關，所以網路不用管粒子怎麼排；補 0 的粒子（mask = 0）不會加進去。
除以 50 只是讓數值大小剛好（50 和每個噴流的平均粒子數，約 42，差不多大）。
改了這個數，存好的權重算出來的分數就會不同，而 cache 偵測不到這種改動，要自己刪掉 cache 重訓。

所有網路輸出 2 個 logit（第 1 個是輕夸克、第 2 個是 H→bb），用 softmax 轉成機率。

注意：層的順序和名稱不要改。建立網路時是照順序用亂數初始化權重的，而且存下來的權重是用名稱對應的，
順序一換，重訓的結果就不同，cache 裡的權重也讀不回來。
"""
from __future__ import annotations

import torch
from torch import nn


class NotebookCNN(nn.Module):
    """老師的 notebook 裡的 CNN。輸入：(batch, 1, 32, 32) 的影像。"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 32x32 -> 16x16
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


def conv_bn(c_in: int, c_out: int) -> nn.Sequential:
    """Conv(3x3) -> BatchNorm -> ReLU。後面接了 BatchNorm，conv 的 bias 會被減掉，所以不用 bias。"""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    )


class TagCNN(nn.Module):
    """較深的 CNN。輸入：(batch, c_in, 32, 32) 的影像，和（可選的）n_global 個噴流整體特徵。"""

    def __init__(self, c_in: int, n_global: int = 0):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(c_in, 16),
            conv_bn(16, 32),
            nn.MaxPool2d(2),          # 16x16
            conv_bn(32, 64),
            nn.MaxPool2d(2),          # 8x8
            conv_bn(64, 64),
            nn.MaxPool2d(2),          # 4x4
            nn.Flatten(),             # 64*4*4 = 1024 個數
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 16 + n_global, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x, g=None):
        h = self.features(x)
        if g is not None:
            h = torch.cat([h, g], 1)  # 把噴流整體特徵接在影像特徵後面
        return self.head(h)


class MLP(nn.Module):
    """全連接網路：n_in -> 128 -> 128 -> 2，每個隱藏層後面接 Dropout(0.1)。"""

    def __init__(self, n_in: int, hidden=(128, 128)):
        super().__init__()
        layers = []
        d = n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, 2))

    def forward(self, x):
        return self.net(x)


class PFN(nn.Module):
    """Particle Flow Network。輸入：粒子特徵 x (batch, 96, n_feat)、mask (batch, 96)、整體特徵 g (batch, n_global)。"""

    def __init__(self, n_feat: int, n_global: int, latent: int = 128):
        super().__init__()
        self.phi = nn.Sequential(      # 每個粒子各自通過的小網路
            nn.Linear(n_feat, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, latent),
            nn.ReLU(),
        )
        self.f = nn.Sequential(        # 加總之後的分類網路
            nn.Linear(latent + n_global, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x, mask, g):
        per_particle = self.phi(x)                          # (batch, 96, latent)
        per_particle = per_particle * mask.unsqueeze(-1)    # 補 0 的粒子乘 0
        h = per_particle.sum(1) / 50.0                      # 對粒子加總；除以 50 的原因見檔案開頭
        return self.f(torch.cat([h, g], 1))
