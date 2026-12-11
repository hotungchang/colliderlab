# dimuon 子套件：模組、公式與 notebook 對照

Task 1：用 100,000 對 μ⁺μ⁻ 算 invariant mass，對 8 個粒子峰（ω、φ、J/ψ、ψ(2S)、Υ(1S/2S/3S)、Z）做 binned Poisson likelihood fit，
和 PDG 比較。程式在 `colliderlab/dimuon/`。表裡的 notebook cell 編號指作業階段的解答 notebook（`Task1_solution`，沒有放進 repo；它的輸出存在 `tests/reference/`，是比對的標準）。

## 模組、函數、公式

| 模組 | 函數／類別 | 實作的公式或步驟 | notebook cell |
|---|---|---|---|
| `data.py` | `pair_mass` | 用 `kinematics.invariant_mass`：E = √(\|p⃗\|² + m²)、M = √((E₁+E₂)² − \|p⃗₁+p⃗₂\|²)；float32 計算後轉 float64 | 3 |
| `data.py` | `load_dimuon`、`DimuonData` | 讀 ROOT、檢查每一對電荷相反（q₁q₂ < 0） | 3 |
| `pdg.py` | `load_reference` | 用 `pdg` 套件讀質量、寬度、μ⁺μ⁻ 分支比；沒有套件時用抄下來的數值 | 5 |
| `pdg.py` | `fmt_pm`、`fmt_br` | 誤差取兩位有效數字；BR 大於 0.1% 用百分比，否則 × 10^k | 7 |
| `lineshapes.py` | `exp_poly` | b(x) = exp(c₀ + c₁t + c₂t² + …)，t = (2x − lo − hi)/(hi − lo) | 7 |
| `lineshapes.py` | `gaussian` | N·exp(−(x−m)²/2σ²)/(σ√(2π)) | 13 |
| `lineshapes.py` | `voigt` | N·(Breit-Wigner ⊗ Gaussian)(x − m)，Lorentzian 半寬 = Γ/2 | 7 |
| `lineshapes.py` | `crystal_ball` | Gaussian 核心 + 左邊 power-law 尾巴（α、n） | 7 |
| `lineshapes.py` | `cb_plus_gauss` | N·[(1−f₂)·CB + f₂·Gaussian(k₂σ)] | 11 |
| `binned_fit.py` | `BinnedFit.deviance` | D = 2 Σ[μᵢ − nᵢ + nᵢ ln(nᵢ/μᵢ)]，μᵢ = density(格中心) × 格寬 | 7 |
| `binned_fit.py` | `BinnedFit.run` | MIGRAD + HESSE（errordef = 1），不收斂就丟錯 | 7 |
| `binned_fit.py` | `BinnedFit.signal_in_range` | S = ∫ density_key dx（梯形法）；σ_S = √(gᵀCg)，g = ∂S/∂p 用中央差分 | 7 |
| `binned_fit.py` | `BinnedFit.plot` | 資料 + fit + 各成分，下面是 pull = (n − μ)/√μ；`legend_cols` 控制圖例欄數；回傳 Figure | 7 |
| `binned_fit.py` | `use_dimuon_style` | 呼叫 `use_style()` 後把 font.size 改成 17（Task 1 的圖字比較大；`style.py` 三個 Task 共用，不動它） | 7 |
| `binned_fit.py` | `background_start` | 背景起始值：平的，b₀ = ln(平均每格事件數 / 格寬) | 7 |
| `resonances.py` | `omega_phi` | 兩個 Voigt（Γ 固定為 PDG，σ = r·m，共用 r）+ 二次 exp_poly | 9 |
| `resonances.py` | `charmonium` | (CB + 寬 Gaussian)×2，ψ(2S) 的 σ = σ_J/ψ·m_ψ(2S)/m_J/ψ；`fixed_n` 可固定尾巴指數 | 11 |
| `resonances.py` | `charmonium_tail_check` | n 固定在 1.5、2、3、5、10 再 fit，看峰位最多動多少 | 11 |
| `resonances.py` | `charmonium_single_cb` | 第一次嘗試：只有一個 Crystal Ball（和 nominal 比 D/ndf） | 11 |
| `resonances.py` | `upsilon` | 三個 Gaussian（σₖ = σ₁·mₖ/m₁）+ 三次 exp_poly | 13 |
| `resonances.py` | `z`、`z_range_variants` | Voigt（Γ_Z 固定為 PDG）+ 一次 exp_poly；換 5 個 fit 範圍 | 15 |
| `single_peak.py` | `fit_single_peak` | **新功能**：一個峰（gauss／voigt／crystal_ball）+ exp_poly，起始值自動決定，給互動 app 用 | （不在 notebook） |
| `summary.py` | `resolution` | σ_eff = σ₁·√((1−f₂) + f₂k₂²)（把 Crystal Ball 的核心當成寬度 σ₁ 的 Gaussian，和較寬的 Gaussian 合起來的 rms 寬度；Crystal Ball 的尾巴不算在內） | 17 |
| `summary.py` | `peak_rows` | 結果總表；pull = (m_fit − m_PDG)/δm | 17 |
| `summary.py` | `z_range_syst`、`z_total_error`、`_z_row` | 系統誤差 = (max m_Z − min m_Z)/2；總誤差 = √(stat² + syst²)；`_z_row` 從結果總表找出 Z 那一列（`z_total_error` 和 `z_comparison_lines` 共用） | 15、19 |
| `summary.py` | `relative_to_pdg` | (m_fit/m_PDG − 1) × 1000 [‰] | 19 |
| `summary.py` | `build_results`、`save_results` | 存成 `results/task1_results.json` | 23 |
| `summary.py` | `table_lines`、`z_comparison_lines` | 印在畫面上的文字：作業要求的結果表；Z 和 PDG 的比較（誤差含統計和 fit 範圍）與每個峰的相對差 | 17、19 |
| `figures.py` | `plot_mass_offsets`、`plot_spectrum`、`fit_figures` | 相對 PDG 的差、整個質量譜（log-log）、5 張 fit 圖的標題與檔名 | 9–21 |
| `pipeline.py` | `run_analysis`、`Analysis` | 依序做所有 fit，收成一個物件（CLI 和測試共用） | 9–19 |
| `cli.py` | `register`、`run`、`_run_all`、`_run_region`、`_save` | `python -m colliderlab dimuon [--region …]`：`run` 讀資料和 PDG 值，沒指定 `--region` 就呼叫 `_run_all`（全部的 fit、印表、存圖和 JSON），指定了就呼叫 `_run_region`（只做那一個區間）；`_save` 存圖並關掉 | — |

模組切法和建議的差別：多了 `single_peak.py`（新功能獨立一個檔，不碰 nominal 分析）、`figures.py`（兩張非 fit 的圖，讓 `summary.py` 只放數字）、
`pipeline.py`（把所有 fit 串起來，CLI 和測試都從這裡拿結果）；`charmonium_shape` 改名 `cb_plus_gauss` 放在 `lineshapes.py`，因為它只是一個形狀。

## 老師的 notebook vs. 新加的

老師的 notebook（`Task1_dimuon_mass`）已經有：下載資料、讀 ROOT 檔、E = √(p² + m²)、invariant mass M 的公式、
幾張 histogram（整個譜、Z 區、低質量區、ω/φ 區…）、問題「Z 峰和 PDG 一不一致」、「ω、φ 衰變成 μμ 的比例」。

新加的：PDG 數值（用 `pdg` 套件）、所有的 binned Poisson fit（`iminuit`）和各區間的模型選擇（Voigt、Crystal Ball、
Crystal Ball + 寬 Gaussian、三個 Gaussian）、fit 品質（D/ndf、pull 圖）、
範圍內訊號數與誤差傳遞、J/ψ 尾巴指數的檢查、Z 的 fit 範圍系統誤差、結果總表、相對 PDG 的比較圖、log-log 的整個質量譜、存成 JSON。

## 指令與時間

在 repo 最上層（用自己的 Python 環境）：

| 指令 | 做什麼 | 時間（這台電腦） |
|---|---|---|
| `python -m colliderlab dimuon` | 全部的 fit、7 張圖、`results/task1_results.json` | 約 9–15 秒 |
| `python -m colliderlab dimuon --region z` | 只做 Z 的 fit，圖存到 `results/partial/task1_fit_z.png`（不蓋掉 `results/` 的完整結果），印參數表 | 約 4–10 秒（大部分是載入套件和 PDG） |
| `pytest tests/test_dimuon_*.py` | 快的單元測試（toy 資料、公式的性質） | 約 5–9 秒 |
| `pytest tests/test_dimuon_*.py -m slow` | 用真實資料重跑整個分析，和 `tests/reference/task1_results.json` 逐個數字比（相對誤差 ≤ 1e-9）、CLI、`fit_single_peak` 對照 nominal | 約 21 秒 |

結果：`results/task1_results.json` 的每個數字和參考檔完全相同（bit-for-bit 相等），不只是在容許範圍內。

## fit_single_peak（互動 app 用）

`fit_single_peak(masses, lo, hi, nbins, shape, bkg_order=2, mass_start=None)` 回傳已經 fit 好的 `BinnedFit`。

- 起始值：峰位置 = 最高那一格的中心（或 `mass_start`）；σ = 範圍的 1/20；N = Σ max(nᵢ − median(n), 0)；背景是平的。
- 限制：m 在 [lo, hi]、σ 在 [格寬/4, 範圍/3]、N ≥ 0；Voigt 的自然寬度 Γ 自由、下限 0；Crystal Ball 的 α、n 用和 nominal 一樣的限制。
- 峰停在限制上時（例如資料沒有自然寬度，Γ = 0），HESSE 在邊界算不出好的 covariance，所以用 `run(tolerate_limit=True)`：
  把停在限制上的參數固定住（ndf 多 1）再算 HESSE。nominal 分析不用這個選項。
