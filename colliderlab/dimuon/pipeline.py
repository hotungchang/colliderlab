"""Task 1 的整個分析流程：把所有 fit 依序做完，收在一個 Analysis 裡。

流程（對應 notebook 的第 4–9 節）：
    ω/φ → J/ψ/ψ(2S)（nominal、n 固定的檢查、第一次嘗試的單一 Crystal Ball）→ Υ → Z（和換範圍的版本）
    → 結果總表 → 和 PDG 比較

CLI 和測試都從這裡拿結果；畫圖和存檔在 figures.py、summary.py、cli.py。
"""
from __future__ import annotations

from dataclasses import dataclass

from colliderlab.dimuon import resonances, summary
from colliderlab.dimuon.binned_fit import BinnedFit


@dataclass
class Analysis:
    """一次完整分析的所有結果。"""

    source: str  # PDG 數值的來源說明
    reference: dict  # PDG 參考值
    fits: dict[str, BinnedFit]  # 區間名稱 → nominal fit：omega_phi、charmonium、upsilon、z
    tail_check: dict  # J/ψ 尾巴指數 n 固定在別的值的檢查
    single_cb: BinnedFit  # J/ψ 第一次嘗試（只有一個 Crystal Ball）
    z_variants: dict  # (lo, hi) → 不同 fit 範圍的 Z fit
    z_syst: float  # Z 峰位的 fit 範圍系統誤差 [GeV]
    rows: list[dict]  # 結果總表

    def results(self) -> dict:
        """要存成 task1_results.json 的內容。"""
        return summary.build_results(self.source, self.rows, self.z_syst, self.z_variants, self.fits,
                                     self.tail_check, self.single_cb)


def run_analysis(masses, reference: dict, source: str) -> Analysis:
    """對質量 array `masses` 做所有的 fit，回傳 Analysis。"""
    fits = {
        "omega_phi": resonances.omega_phi(masses, reference),
        "charmonium": resonances.charmonium(masses),
        "upsilon": resonances.upsilon(masses),
        "z": resonances.z(masses, reference),
    }
    tail_check = resonances.charmonium_tail_check(masses, fits["charmonium"])
    single_cb = resonances.charmonium_single_cb(masses, fits["charmonium"])
    z_variants = resonances.z_range_variants(masses, reference)
    rows = summary.peak_rows(fits, reference)
    return Analysis(source=source, reference=reference, fits=fits, tail_check=tail_check, single_cb=single_cb,
                    z_variants=z_variants, z_syst=summary.z_range_syst(z_variants), rows=rows)
