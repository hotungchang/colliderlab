"""結果總表、和 PDG 的比較、存成 results/task1_results.json。

    resolution          每個峰的解析度 σ（J/ψ 用兩個 Gaussian 合起來的 σ_eff）
    peak_rows           每個峰一列：fit 的峰位 m ± δm、PDG 質量、訊號數、pull = (m - m_PDG) / δm
    z_range_syst        Z 的 fit 範圍系統誤差 = (最大 m_Z - 最小 m_Z) / 2
    relative_to_pdg     相對差 (m_fit / m_PDG - 1) × 1000 [‰]
    build_results       全部放進一個 dict（和解答 notebook 存的 JSON 同樣的 key）
    table_lines 等      印在畫面上的文字
"""
from __future__ import annotations

import numpy as np

from colliderlab.dimuon.pdg import PARTICLES, fmt_br
from colliderlab.paths import save_json

# 每個粒子在哪個 fit 區間
PEAK_REGION = {"omega": "omega_phi", "phi": "omega_phi", "jpsi": "charmonium", "psi2s": "charmonium",
               "ups1s": "upsilon", "ups2s": "upsilon", "ups3s": "upsilon", "z": "z"}


def resolution(key: str, p: dict) -> float:
    """峰 `key` 的解析度 σ [GeV]；p 是它所在那個 fit 的參數 {名稱: 值}。

    ω、φ：σ = r * m。Υ：σ = s_ups1s * m / m_ups1s（按質量比例）。Z：σ 就是參數 s_z。
    J/ψ、ψ(2S)：核心 σ1 = s_jpsi * m / m_jpsi，再和較寬的 Gaussian（佔 f2、寬度 k2 * σ1）合起來，
    σ_eff = σ1 * sqrt((1 - f2) + f2 * k2^2)。這是把 Crystal Ball 的核心當成寬度 σ1 的 Gaussian
    算出來的 rms 寬度，Crystal Ball 的尾巴沒有算進去。
    """
    if key in ("omega", "phi"):
        return p["r"] * p[f"m_{key}"]
    if key in ("jpsi", "psi2s"):
        core = p["s_jpsi"] * p[f"m_{key}"] / p["m_jpsi"]
        return core * np.sqrt((1 - p["f2"]) + p["f2"] * p["k2"]**2)
    if key.startswith("ups"):
        return p["s_ups1s"] * p[f"m_{key}"] / p["m_ups1s"]
    return p["s_z"]


def peak_rows(fits: dict, reference: dict) -> list[dict]:
    """結果總表的每一列（每個粒子一列）。

    訊號數是訊號在 fit 範圍內的積分（Crystal Ball 和 Voigt 的尾巴會延伸到範圍外，
    所以不直接用參數 N），誤差用 HESSE 的 covariance 傳遞。
    pull = (m_fit - m_PDG) / δm_fit，δm_fit 只有 fit 的統計誤差（PDG 的誤差、Z 的 fit 範圍系統誤差都沒算進去）；
    |pull| 小於 2 左右就算在統計誤差內一致。
    """
    rows = []
    for key, _name, _label, _quarks in PARTICLES:
        fit = fits[PEAK_REGION[key]]
        ref = reference[key]
        mass, mass_err = fit.p[f"m_{key}"], fit.e[f"m_{key}"]
        n_signal, n_signal_err = fit.signal_in_range(key)
        rows.append(dict(key=key, label=ref["label"], quarks=ref["quarks"], pdg_mass=ref["mass"],
                         pdg_mass_err=ref["mass_err"], pdg_width=ref["width"], br=ref["br"], br_err=ref["br_err"],
                         br_text=fmt_br(ref["br"], ref["br_err"]), fit_mass=mass, fit_mass_err=mass_err,
                         fit_sigma=resolution(key, fit.p), n_signal=n_signal, n_signal_err=n_signal_err,
                         n_parameter=fit.p[f"N_{key}"], pull=(mass - ref["mass"]) / mass_err))
    return rows


def z_range_syst(z_variants: dict) -> float:
    """Z 峰位的 fit 範圍系統誤差：不同 fit 範圍得到的 m_Z 裡，最大和最小差的一半 [GeV]。

    z_variants 是 resonances.z_range_variants 的結果，分析裡只有 Z_VARIANT_RANGES 那五個範圍，
    不含 nominal fit 的 80–102 GeV（nominal 的 m_Z 沒有算進最大、最小）。
    只反映結果對 fit 範圍有多敏感，不包含其他來源（例如動量刻度、峰形的選擇）。
    """
    masses = np.array([f.p["m_z"] for f in z_variants.values()])
    return 0.5 * (masses.max() - masses.min())


def z_total_error(rows: list[dict], z_syst: float) -> float:
    """Z 峰位的總誤差 sqrt(統計^2 + fit 範圍^2) [GeV]。"""
    z_row = _z_row(rows)
    return float(np.hypot(z_row["fit_mass_err"], z_syst))


def _z_row(rows: list[dict]) -> dict:
    """總表裡 Z 的那一列。"""
    for r in rows:
        if r["key"] == "z":
            return r


def relative_to_pdg(rows: list[dict], z_syst: float) -> dict:
    """每個峰和 PDG 的相對差 (m_fit/m_PDG - 1) 和它的誤差，單位 ‰。Z 的誤差再加上 fit 範圍。"""
    z_total = z_total_error(rows, z_syst)
    rel = {}
    for r in rows:
        offset = 1e3 * (r["fit_mass"] / r["pdg_mass"] - 1)
        if r["key"] == "z":
            error = 1e3 * z_total / r["pdg_mass"]
        else:
            error = 1e3 * r["fit_mass_err"] / r["pdg_mass"]
        rel[r["key"]] = (offset, error)
    return rel


def build_results(source: str, rows: list[dict], z_syst: float, z_variants: dict, fits: dict, tail_check: dict,
                  single_cb) -> dict:
    """要存成 JSON 的所有數字。key 和解答 notebook 存的 task1_results.json（tests/reference/）一樣。

    fit_quality 和 jpsi_model_choice 裡的 D 是 Poisson deviance，圖上寫的 Poisson χ² 就是它。
    """
    z_masses = {}  # "lo-hi" -> [m_Z, 誤差]
    for (lo, hi), f in z_variants.items():
        z_masses[f"{lo}-{hi}"] = [f.p["m_z"], f.e["m_z"]]
    fit_quality = {}  # 區間 -> [D, ndf]
    for name, f in fits.items():
        fit_quality[name] = [f.minuit.fval, f.ndf]
    nominal = fits["charmonium"]
    model_choice = dict(single_cb=dict(D=single_cb.minuit.fval, ndf=single_cb.ndf, m_jpsi=single_cb.p["m_jpsi"]),
                        nominal=dict(D=nominal.minuit.fval, ndf=nominal.ndf, m_jpsi=nominal.p["m_jpsi"]))
    return dict(source=source, rows=rows, z_fit_range_syst=z_syst, z_variants=z_masses, fit_quality=fit_quality,
                relative_to_pdg_permille=relative_to_pdg(rows, z_syst), jpsi_tail_check=tail_check,
                jpsi_model_choice=model_choice)


def save_results(results: dict, filename: str = "task1_results.json"):
    """存到 results 資料夾，回傳路徑。"""
    return save_json(filename, results)


# ---------------------------------------------------------------- 印在畫面上的文字

def table_lines(rows: list[dict]) -> list[str]:
    """作業要求的表格：粒子、PDG 質量、分支比、fit 的峰位、解析度、範圍內的訊號數、pull。"""
    lines = [f"{'particle':10s}{'PDG mass [GeV]':>22s}{'BR(μμ)':>24s}{'fitted peak [GeV]':>24s}"
             f"{'σ_res [MeV]':>13s}{'N in range':>14s}{'pull':>7s}"]
    for r in rows:
        lines.append(f"{r['label']:10s}{r['pdg_mass']:>13.5f} ± {r['pdg_mass_err']:.5f}{r['br_text']:>24s}"
                     f"{r['fit_mass']:>15.4f} ± {r['fit_mass_err']:.4f}{1000 * r['fit_sigma']:>13.1f}"
                     f"{r['n_signal']:>9.0f} ± {r['n_signal_err']:<4.0f}{r['pull']:>7.1f}")
    return lines


def z_comparison_lines(rows: list[dict], z_syst: float) -> list[str]:
    """Z 的 fit 結果和 PDG 的比較（誤差包含統計和 fit 範圍兩項），和每個峰的相對差。"""
    z_row = _z_row(rows)
    z_total = z_total_error(rows, z_syst)
    diff = z_row["fit_mass"] - z_row["pdg_mass"]
    lines = [f"Z: fit {z_row['fit_mass']:.3f} ± {z_row['fit_mass_err']:.3f} (stat) ± {z_syst:.3f} (fit range) GeV  "
             f"vs  PDG {z_row['pdg_mass']:.4f} GeV, diff {diff:+.3f} GeV = {diff / z_total:+.1f} sigma (stat+syst)",
             "fit / PDG − 1:"]
    rel = relative_to_pdg(rows, z_syst)
    for r in rows:
        lines.append(f"  {r['label']:9s} {rel[r['key']][0]:+.2f} ± {rel[r['key']][1]:.2f} ‰   (pull {r['pull']:+.1f})")
    return lines
