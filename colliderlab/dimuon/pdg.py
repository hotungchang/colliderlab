"""PDG（Particle Data Group）的參考值，和印數字用的小函數。

PDG 是粒子物理的「標準答案」：每個粒子的質量、寬度、衰變分支比（branching ratio, BR）。
我們只拿來和自己 fit 出來的峰位置比較，以及當 fit 的起始值；ω、φ、Z 的自然寬度直接用 PDG 的值。

load_reference 用 pdg 套件讀 PDG 2026，沒有套件就用抄下來的數值；fmt_pm、fmt_br 把數字寫成文字。
"""
from __future__ import annotations

import warnings

import numpy as np

# key, PDG 裡的名字, 圖上的標籤, quark 組成
PARTICLES = [
    ("omega", "omega(782)", "ω(782)", "(uū+dd̄)/√2"),
    ("phi", "phi(1020)", "φ(1020)", "ss̄"),
    ("jpsi", "J/psi(1S)", "J/ψ(1S)", "cc̄"),
    ("psi2s", "psi(2S)", "ψ(2S)", "cc̄"),
    ("ups1s", "Upsilon(1S)", "Υ(1S)", "bb̄"),
    ("ups2s", "Upsilon(2S)", "Υ(2S)", "bb̄"),
    ("ups3s", "Upsilon(3S)", "Υ(3S)", "bb̄"),
    ("z", "Z", "Z boson", "elementary (weak boson)"),
]

# 沒有 pdg 套件時的備用數值：mass, mass_err, width [GeV], BR(μμ), BR 的誤差（PDG 2026）
FALLBACK = {
    "omega": (0.782656, 0.000129, 0.00868, 7.40e-5, 1.80e-5),
    "phi": (1.019460, 0.0000156, 0.004249, 2.86e-4, 0.22e-4),
    "jpsi": (3.096900, 0.0000062, 0.0000926, 0.05961, 0.00033),
    "psi2s": (3.686097, 0.0000106, 0.000293, 8.0e-3, 0.6e-3),
    "ups1s": (9.460400, 0.0000984, 0.0000540, 0.0248, 0.0004),
    "ups2s": (10.0234, 0.0005, 0.0000320, 0.0193, 0.0017),
    "ups3s": (10.3551, 0.0005, 0.0000203, 0.0218, 0.0021),
    "z": (91.1879, 0.0020, 2.4955, 0.033662, 0.000066),
}


def _read_pdg_api() -> tuple[dict, str]:
    """用官方 pdg 套件讀每個粒子的質量、寬度和 μ⁺μ⁻ 分支比。"""
    import pdg

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pdg 套件的 warning 和這裡無關，不要印出來
        api = pdg.connect()
        reference = {}
        for key, name, _label, _quarks in PARTICLES:
            particle = api.get_particle_by_name(name)
            # 在所有衰變模式裡找 "... --> mu+ mu-" 那一個
            fraction = None
            for b in particle.branching_fractions():
                products = b.description.split("-->")[-1].strip()
                if products == "mu+ mu-":
                    fraction = b
                    break
            reference[key] = dict(mass=particle.mass, mass_err=particle.mass_error, width=particle.width,
                                  br=fraction.value, br_err=fraction.error)
    return reference, f"PDG {api.edition} via the official pdg Python API"


def load_reference() -> tuple[dict, str]:
    """回傳 ({key: {mass, mass_err, width, br, br_err, label, quarks}}, 資料來源的說明)。"""
    try:
        reference, source = _read_pdg_api()
    except Exception:  # 沒有 pdg 套件（或讀不到資料）：用上面抄下來的數字
        reference = {}
        for key, (mass, mass_err, width, br, br_err) in FALLBACK.items():
            reference[key] = dict(mass=mass, mass_err=mass_err, width=width, br=br, br_err=br_err)
        source = "PDG 2026 (hard-coded fallback)"
    for key, _name, label, quarks in PARTICLES:
        reference[key].update(label=label, quarks=quarks)
    return reference, source


def fmt_pm(v, e) -> str:
    """把 v ± e 寫成文字，誤差取兩位有效數字。e 要大於 0（e = 0 時 log10 算不出來）。"""
    digits = max(0, 1 - int(np.floor(np.log10(e))))
    return f"{v:.{digits}f} ± {e:.{digits}f}"


def fmt_br(v, e) -> str:
    """分支比的文字：大於或等於 0.1% 用百分比，否則用 × 10^k。"""
    if v >= 1e-3:
        return f"({fmt_pm(100 * v, 100 * e)}) %"
    k = int(np.floor(np.log10(v)))
    return f"({fmt_pm(v / 10**k, e / 10**k)}) × 10^{k}"
