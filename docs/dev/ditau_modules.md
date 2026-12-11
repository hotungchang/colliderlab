# ditau 子套件：模組對照表

H → ττ 質量回歸。目標：用小型 neural network 修正 REC τ 的動量，讓重建的 M(ττ) 越窄越好（看 rms）。
來源是作業階段的解答 notebook（`Task2_solution`，沒有放進 repo；它的輸出存在 `tests/reference/`，是比對的標準）；「cell」欄是那本 notebook 的 cell 編號。

## 模組 / 函數 / 公式 / 來源

| 模組 | 函數 / 類別 | 實作的公式或步驟 | notebook cell |
|---|---|---|---|
| `data.py` | `load_columns` | 讀 TTree，全部轉 float64 | 3 |
| | `split_events` | 依 GEN 動量分組 → `permutation` 排組別 → 累積比例切 70/15/15 → 各份內洗牌 | 3 |
| | `vecs`、`split_momenta`、`DitauData`、`Momenta` | 取第 i 顆 τ 的動量 (N,3) 和質量；打包 REC / GEN | 3 |
| `metrics.py` | `tau_pair_mass` | M = √((E₁+E₂)² − \|p⃗₁+p⃗₂\|²)（呼叫 `kinematics.invariant_mass`） | 3 |
| | `summarize`、`sigma68` | mean、rms = std(M)、rms/mean、median、σ68 = (q84 − q16)/2 | 3 |
| | `tau_resolution` | r = \|p_修正\|/\|p_gen\| − 1 的 rms 和 σ68 | 3 |
| `features.py` | `features`、`phys_features` | 輸入 raw6 / raw8 / phys（pT、η、Δφ、log M_vis…，轉動不變） | 7 |
| | `local_frame` | û = p/\|p\|、ê₁ = (−ûy, ûx, 0)/\|…\|、ê₂ = û × ê₁ | 7 |
| | `targets` | ratio = |p_gen|/|p_rec|；log = log ratio；local3d = log(p_gen·û/\|p_rec\|)、兩個小角度（限制在 ±0.1） | 7 |
| | `decode` | targets 的反運算：p = r·t、p = r·eᵗ、p = \|r\|eᵗ⁰(û + t₁ê₁ + t₂ê₂) | 7 |
| | `dataset` | 一份事件 → (輸入, 目標) | 7 |
| `model.py` | `MLP`、`predict` | 全連接網路 Linear→激活→(Dropout)；分批預測 | 9 |
| `train.py` | `train` | MSE、Adam / AdamW、cosine 學習率、每 epoch 一次 validation、early stopping、留最佳權重（`best_epoch` 在迴圈裡記，validation loss 是 NaN 也不會記錯） | 9 |
| `trained.py` | `ExperimentConfig`、`TrainedModel` | REC → features → 標準化 → 網路 → 還原 → decode → M(ττ) | 13（`correct`） |
| | `short_name`、`cache_path` | "E3 physics features" → "E3"；網路存檔路徑 `results/task2_cache/<代號>.pt` | 無 |
| | `save_trained`、`load_trained` | 存 / 讀 `results/task2_cache/<E?>.pt`（新功能） | 無 |
| `experiments.py` | `EXPERIMENTS`、`SMALL`、`DEEP` | E0–E6 的設定 | 11 |
| | `Outcome`、`resolve_names`、`log_line` | 一次跑實驗的全部產出；把 E0–E6 代號換成完整名稱（順序固定 E0 → E6）；訓練記錄的一行 | 11、13 |
| | `baseline_results` | 不修正；固定縮放 s = mean(\|p_gen\|)/mean(\|p_rec\|)（用 train） | 5 |
| | `train_experiment`、`evaluate`、`run_experiments` | 標準化 x' = (x − μ)/σ → 訓練 → test 指標（`train_experiment` 的 `seed` 預設 2026，換 seed 再訓練時才換） | 13 |
| `analysis.py` | `perfect_regression`、`no_network_prior` | 網路猜對目標時的 M(ττ)（完美回歸）；p × 125/M_vis | 17 |
| | `add_ceiling`、`comparison_pairs` | 把完美回歸的 rms 寫進各網路實驗的結果；決定每個網路要和哪一種完美回歸比（E3–E5 比 magnitude，E6 比 3 directions） | 17 |
| | `bootstrap_widths`、`width_intervals`、`paired_differences` | 重抽 1000 次的 rms、σ68 的 95% 區間；配對差 | 19 |
| | `interval`、`_pair_label` | 95% 區間 = 第 2.5 和 97.5 百分位數；配對差的名字（實驗寫代號，完美回歸寫全名） | 19 |
| | `input_test` | 換四種輸入、兩個 seed，看 E3 的進步來自哪個輸入 | 21 |
| | `features_test`、`run_inputs` | 四種輸入的特徵；用 E2、E3 的小網路（目標 ratio）換輸入和 seed 各訓練一次，量 test 的寬度 | 21 |
| | `direction_report`、`angle` | θ = arccos(a·b/\|a\|\|b\|)；E6 轉了多少方向、方向量錯的事件 | 24 |
| | `seed_test`、`rerun` | 換 torch seed 再訓練：E0 用 seed 0–7，E1–E6 用 seed 0、1，其他設定不變，記 test 的 mean、rms、σ68（結果檔的 `e0_seeds`、`seed_runs`） | 27 |
| `plots.py` | `plot_mass_comparison`、`plot_rms_bars`、`plot_loss_curves` | 三張圖 | 30、32、34 |
| `pipeline.py` | `run_task2` | 串起全部步驟並存結果 | 36 |
| | `results_table`、`bootstrap_table`、`analyse`、`make_figures` | 結果表（test set）；bootstrap 區間表；第 8–12 節的分析（回傳要存進 JSON 的 dict）；畫三張圖並存檔 | 7、9、17–27、30–34 |
| `cli.py` | `register`、`run` | `python -m colliderlab ditau`（`--experiments`、`--skip-seeds`） | 無 |

## 老師的 notebook 有的 vs 新加的

老師的 notebook（`Task2_Htautau_regression`）有：
- 讀 ROOT 檔、逐列隨機 70/30 切分、REC 和 GEN 的 τ 質量 / 動量 / M(ττ) 比較圖；
- 固定縮放（p × mean(|p_gen|)/mean(|p_rec|)，用 train 算，τ 質量設成 PDG 值）；
- 一個 6 → 64 → 2 的 MLP（目標 gen_p/rec_p），用 DataLoader 訓練。

新加的：
- 依 GEN 動量分組的 70/15/15 切分（避免同一個事件跨 train / test）、validation 選 epoch；
- E1–E6 的七個實驗（標準化、rec_m、轉動不變特徵、較深的網路、log 目標、三個方向）；
- 完美回歸的寬度、bootstrap 區間、輸入分析、方向分析、換 seed 再訓練、三張圖、JSON 結果。

套件新增的（notebook 沒有）：`save_trained` / `load_trained`（訓練後存網路，App 不用重訓就能畫質量分佈）、
`--experiments` 選項、實驗和流程拆成模組。

## 指令與時間

```
python -m colliderlab ditau                       # 全部：E0–E6、分析（含換 seed 再訓練）、三張圖、results/task2_results.json（約 25–35 分鐘）
python -m colliderlab ditau --skip-seeds          # 同上，但不做換 seed 再訓練（約 10 分鐘上下，是還沒有換 seed 時的時間）；輸出改存到 results/partial/
python -m colliderlab ditau --experiments E0 E3   # 只跑一部分（E0 約 30 秒）；所有輸出（JSON、圖、訓練記錄、cache）改存到 results/partial/，不動 results/ 裡完整執行的檔案
pytest                                            # 快速測試（整個 repo 約 35 秒，其中 ditau 的約 7 秒）
pytest -m slow tests/test_ditau_reference.py      # 完整重跑並逐項和 tests/reference 比對（約 25–35 分鐘：完整流程的那個測試含換 seed 再訓練，占大部分）
```

時間是大約的範圍，會因電腦當時有沒有別的工作而差很多：完整的 `ditau`（含換 seed）在電腦同時有別的工作時量到約 34 分鐘；加 `--skip-seeds` 才是原本的時間。

產出（在 `results/`）：`task2_mass_comparison.png`、`task2_rms_bars.png`、`task2_loss_curves.png`、
`task2_results.json`、`task2_training_log.txt`、`task2_cache/E0.pt … E6.pt`。

```python
from colliderlab.ditau.trained import load_trained
model = load_trained("E6")                      # 也可以寫 "E6 3-direction correction"
mass = model.mass(r1, m1, r2, m2)               # REC 動量 (N,3)、質量 (N,) → 修正後的 M(ττ)
```
