"""把影像、粒子列表和噴流整體特徵整理成每種模型要的輸入 tensor。

    ModelInputs         所有輸入 array（第一個維度都是噴流）
    build_model_inputs  由 JetData 算出 ModelInputs（影像、粒子表、標準化的整體特徵）
    make_inputs         取出一批噴流的輸入 tensor；kind 決定模型要哪些輸入

kind 和模型的對應：img1 = NotebookCNN、TagCNN(1)；img5 = TagCNN(5)；img5+g = TagCNN(5, 11)；
top10 = MLP；pfn = PFN（粒子特徵、mask、整體特徵）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from colliderlab.jets import images, particles, physics
from colliderlab.jets.data import JetData, Split


@dataclass
class ModelInputs:
    """各種模型的輸入 array（第一個維度都是噴流）。"""

    img1: np.ndarray    # (n_jets, 1, 32, 32)  全部粒子的 pT 比例
    img5: np.ndarray    # (n_jets, 5, 32, 32)  5 個 channel
    g_std: np.ndarray   # (n_jets, 11)         標準化後的噴流整體特徵
    top: np.ndarray     # (n_jets, 90)         最硬 10 個粒子
    part: np.ndarray    # (n_jets, 96, 13)     粒子列表
    mask: np.ndarray    # (n_jets, 96)         粒子列表的 mask


def build_model_inputs(data: JetData, split: Split, features: np.ndarray) -> ModelInputs:
    """features 是 physics.global_features(data)。標準化的平均和標準差只用 train 的噴流。"""
    pixels = images.PixelMap(data)
    one_channel, five_channels = images.standard_channels(data)
    img1 = images.build_images(data, pixels, one_channel)
    img5 = images.build_images(data, pixels, five_channels)
    g_std = physics.standardize(features, split.train)
    order, rank = particles.sort_particles(data)
    top = particles.top_particles(data, order, rank)
    part, mask, _, _ = particles.particle_arrays(data, split.train, order, rank)
    return ModelInputs(img1=img1, img5=img5, g_std=g_std, top=top, part=part, mask=mask)


def to_tensor(a: np.ndarray) -> torch.Tensor:
    """numpy array -> torch tensor。"""
    return torch.from_numpy(np.ascontiguousarray(a))


def make_inputs(kind: str, ids: np.ndarray, inputs: ModelInputs) -> tuple:
    """噴流 ids 的輸入 tensor，放在 tuple 裡，呼叫時寫 model(*tuple)。"""
    if kind == "img1":
        return (to_tensor(inputs.img1[ids]),)
    if kind == "img5":
        return (to_tensor(inputs.img5[ids]),)
    if kind == "img5+g":
        return to_tensor(inputs.img5[ids]), to_tensor(inputs.g_std[ids])
    if kind == "top10":
        return (to_tensor(inputs.top[ids]),)
    if kind == "pfn":
        return to_tensor(inputs.part[ids]), to_tensor(inputs.mask[ids]), to_tensor(inputs.g_std[ids])
    raise ValueError(f"不認得的輸入種類 {kind!r}，可用的有 img1、img5、img5+g、top10、pfn")
