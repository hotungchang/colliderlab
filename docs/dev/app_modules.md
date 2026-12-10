# app 子套件：互動網頁介面（Streamlit）

在三個分析子套件上面加一層瀏覽器介面：選參數、看圖和表格、一次看一個事件／噴流。
app 不重新訓練任何網路（用 `results/task2_cache/`、`results/task3_cache/` 裡存好的模型），
畫面上的每個數字都來自套件（或 `results/task*_results.json`），沒有手寫的結果。

## 檔案

| 檔案 | 內容 |
|---|---|
| `main.py` | 入口。用 `st.navigation` 列出四個頁面（選這個做法：標題可以寫中文，頁面檔名不用加數字前綴） |
| `pages/overview.py` | 總覽 |
| `pages/dimuon_page.py` | Dimuon 質量譜 |
| `pages/ditau_page.py` | H→ττ 質量回歸 |
| `pages/jets_page.py` | H→bb jet 分類 |
| `helpers.py` | 非 UI 的邏輯（讀結果、算表格、畫圖）。**不 import streamlit**，所以能用 pytest 測 |
| `cache.py` | `st.cache_data` / `st.cache_resource` 的包裝（只加快取，不做事）；順便把 matplotlib 設成 Agg |
| `cli.py` | `python -m colliderlab app` |

每個頁面檔從上到下執行，最多約 80 行。頁面開頭兩行 `sys.path.insert` 讓 `streamlit run colliderlab/app/main.py`
（工作資料夾不是 repo 最上層時）也找得到 `colliderlab` 套件。

## 頁面 → 顯示什麼 → 呼叫的套件函數

| 頁面 | 顯示什麼 | 呼叫的函數 |
|---|---|---|
| 總覽 | 三個分析各一個代表性的數字：J/ψ 和 Z 的 fit 質量和 PDG 比較、M(ττ) 的 rms（不修正 vs 最好的實驗）、第一個和最好的分類器的 AUC。結果檔不存在時說明用哪個指令產生，不會當掉 | `helpers.read_results`、`headline_dimuon / ditau / jets`（讀 `results/task{1,2,3}_results.json`） |
| Dimuon：整個譜 | 整個質量譜（log-log），選到的 fit 範圍塗色 | `dimuon.data.load_dimuon`、`dimuon.pdg.load_reference`、`dimuon.figures.plot_spectrum` |
| Dimuon：標準分析 | 選一個區間（ω/φ、J/ψ 與 ψ(2S)、Υ、Z），fit 範圍和格數可調（預設 = 分析用的值）；fit 圖（含 pull）、每個峰的 fit 質量 ± 誤差、PDG 質量、差、pull、Poisson χ²/ndf | `dimuon.resonances.omega_phi / charmonium / upsilon / z`、`BinnedFit.plot`、`dimuon.figures.FIT_PLOTS`、`BinnedFit.minuit.fval / ndf` |
| Dimuon：自訂單峰擬合 | 質量範圍、格數、峰形狀（gauss / voigt / crystal_ball）、背景階數；fit 圖、參數表、範圍內事件數、χ²/ndf。不收斂時顯示說明文字 | `dimuon.single_peak.fit_single_peak`、`BinnedFit.signal_in_range` |
| H→ττ：M(ττ) 分佈 | 選要疊的方法（不修正、固定縮放、E0–E6）：test set 的直方圖加 125 GeV 線；每個方法的平均、rms、σ68 | `ditau.data.split_events / split_momenta`、`ditau.experiments.baseline_results`、`ditau.trained.load_trained`（`TrainedModel.mass`）、`ditau.metrics.summarize` |
| H→ττ：單一事件 | 選 test set 的事件（編號或隨機按鈕）和方法：兩顆 τ 的 REC / corrected / GEN 動量，和三個 M(ττ) | `TrainedModel.correct`、`ditau.metrics.tau_pair_mass` |
| H→bb：單一 jet | 選 test set 的 jet（編號、隨機 H→bb、隨機 light-quark）：jet 影像（可選 channel）、粒子表、真實標籤、每個存好的模型給它的分數 | `jets.pipeline.prepare`、`jets.explore.jet_image / jet_particles / score_jets`、`jets.plots.plot_jet` |
| H→bb：ROC | 選模型：ROC 曲線（圖例有 AUC）；選一個模型和 threshold：ε_s、ε_q、背景排斥 1/ε_q、兩類的分數分佈 | `jets.evaluate.roc_points / auc_score`、`jets.explore.working_point`、`results/task3_cache/M*_scores.npy` |

「test set 的第幾個噴流／事件」是固定切分（`split_jets` / `split_events`）test 份裡的位置，這樣模型分數才是沒看過的資料上的分數。

## 驗證（tests/test_app_helpers.py、tests/test_app_pages.py）

- 預設的區間範圍、格數 = `resonances.*` 的預設參數；預設設定的表格數字（質量、誤差、pull、D、ndf）和 `task1_results.json` 一致（相對誤差 ≤ 1e-9）。
- toy 資料（已知峰位置 5.0、σ = 0.2）：三種 shape 的自訂 fit 都要回收參數、事件數。
- 失敗的 fit（範圍裡沒有峰或沒有資料；上下限一樣、寬度 0 也是）回傳說明文字，頁面顯示 `st.error`，沒有 traceback。
- ditau 的方法表（平均、rms、σ68）和 `task2_results.json` 一致（相對誤差 ≤ 1e-6；網路輸出是 float32）；單一事件的修正後 M(ττ) 和整批算的一致；GEN 的 M(ττ) = 125 GeV。
- jets 頁每個模型對某噴流的分數 = `M*_scores.npy` 裡這個噴流的分數（差 ≤ 1e-5）；隨機按鈕選到的 jet 標籤正確；threshold 改變時 ε_s 和 `np.mean` 手算一致。
- 每個頁面用 `streamlit.testing.v1.AppTest` 執行，改 widget（區間、範圍、格數、形狀、方法、事件編號、按鈕、threshold）後檢查輸出。

## 指令與時間

在 repo 最上層（用自己的 Python 環境）：

| 指令 | 做什麼 | 時間（這台電腦） |
|---|---|---|
| `python -m colliderlab app` | 啟動網頁（預設 http://localhost:8501，會開瀏覽器）；`--port N`、`--headless` 可選；一律加 `--client.toolbarMode minimal`（收起右上角 Deploy 和選單） | 約 5 秒啟動 |
| `streamlit run colliderlab/app/main.py` | 同上，直接用 streamlit | 同上 |
| `pytest tests/test_app_*.py` | 快的測試：helpers 單元測試和 dimuon / ditau / 總覽頁面 | 約 1 分鐘 |
| `pytest -m slow tests/test_app_*.py` | jets 頁（要載入 80,000 個噴流） | 約 50 秒 |

頁面第一次載入（含第一次 import 套件和快取）／之後每次改 widget：

| 頁面 | 第一次 | 之後 |
|---|---|---|
| 總覽 | 約 2 秒 | 即時 |
| Dimuon | 約 10 秒（import iminuit、讀 PDG 約 2 秒） | 約 1 秒；J/ψ 的 fit 約 2 秒（同樣的設定第二次用快取） |
| H→ττ | 約 7 秒（切分約 1 秒、載入 7 個網路） | 約 0.3–0.5 秒 |
| H→bb jet | 約 12–19 秒（`prepare()`：讀 80,000 個噴流、建影像和粒子表） | 約 1.5–2 秒（大部分是兩三張圖轉成 PNG） |

建議錄影前先把每一頁各開一次（快取留在 server 的記憶體裡，換頁不會重算）。

## app 執行時需要的 results/ 檔案

`task1_results.json`、`task2_results.json`、`task3_results.json`（總覽頁）；
`task2_cache/E0.pt … E6.pt`（H→ττ 頁）；`task3_cache/M0, M1, M2, M3, M4, M5, M6, M0L, M1L` 的 `.pt` 和 `_scores.npy`
（jets 頁；`.json` 是 `train.fit` 的快取設定，app 不讀）。另外要有 `data/*.root` 的四個資料檔。

## `helpers.py` 與 `cache.py` 的公開函數

| 檔案 | 函數 / class | 做什麼 |
|---|---|---|
| `helpers.py` | `read_results`、`headline_dimuon`、`headline_ditau`、`headline_jets` | 讀 `results/task<N>_results.json`（檔案不存在時回傳 None 和該用的指令）；總覽頁的代表性數字：J/ψ 和 Z 的 fit 質量和 PDG 比較；M(ττ) 的 rms（不修正 vs 最好的網路）；M0 和 validation AUC 最高的模型的 test AUC |
| `helpers.py` | `load_masses`、`load_pdg` | 100,000 對 μ⁺μ⁻ 的質量；PDG 參考值和來源說明 |
| `helpers.py` | `fit_region`、`region_figure`、`region_peak_rows` | 標準分析：fit 一個區間；它的圖；每個峰的 m ± δm、PDG、差、pull |
| `helpers.py` | `fit_summary`、`parameter_rows`、`signal_events` | D、ndf、D/ndf；每個參數的值、誤差、是否固定；峰在範圍內的事件數 |
| `helpers.py` | `fit_custom_peak`、`custom_figure`、`spectrum_figure` | 自訂單峰 fit 和它的圖；整個質量譜（選到的範圍塗色）。`region_figure`、`custom_figure`、`spectrum_figure` 建好圖之後都呼叫 `_restore_style()`，把字級設回 15：dimuon 的圖會把 matplotlib 的字級改成 17（`use_dimuon_style`），這個設定是全程式共用的，介面四頁在同一個程式裡，不設回去就會留在其他頁 |
| `helpers.py` | `DitauSetup`、`load_ditau_setup` | ditau 頁要用的全部東西（資料、test 動量、各方法的 M(ττ)、存好的網路）；載入它們（不訓練） |
| `helpers.py` | `method_names`、`short_label`、`mass_table`、`mass_figure` | 可選的方法；圖例短名稱；每個方法的平均、rms、σ68；M(ττ) 直方圖 |
| `helpers.py` | `corrected_momenta`、`event_info` | 某方法修正後的兩顆 τ 動量；test 集單一事件的 REC、修正後、GEN 動量和三個 M(ττ) |
| `helpers.py` | `load_jets`、`cached_model_keys`、`model_title`、`test_labels` | 讀噴流並建輸入；有存權重的模型；模型完整名稱；test 集的真實標籤 |
| `helpers.py` | `cached_test_scores`、`jet_scores_all`、`random_test_position` | test 集的存好的分數；每個模型對某個噴流的分數；隨機挑一個指定標籤的 test 噴流 |
| `helpers.py` | `jet_particle_rows`、`jet_figure` | 噴流的粒子表（pT 由大到小）；噴流影像 |
| `helpers.py` | `roc_figure`、`score_figure`、`threshold_summary` | ROC 曲線；兩類的分數分佈；threshold 的 ε_s、ε_q、背景排斥 |
| `cache.py` | `masses`、`pdg`、`region_fit`、`custom_fit`、`ditau_setup`、`jets` | 對應 `helpers.load_masses`、`load_pdg`、`fit_region`、`fit_custom_peak`、`load_ditau_setup`、`load_jets` 的 `st.cache_*` 包裝 |
| `cli.py` | `register`、`run` | 把 `app` 子命令加進命令列（`--port`、`--headless`）；`run` 用 `python -m streamlit run main.py` 開網頁，直到按 Ctrl+C |
| `pages/*.py` | `show_fit`、`pick_random_event`、`pick_random_jet`、`show_missing` | 頁面檔裡的小函數：dimuon 頁畫 fit 圖和表；ditau 頁、jets 頁的「隨機」按鈕的 callback（把隨機選到的編號存進 `st.session_state`）；總覽頁在結果檔不存在時顯示說明 |


## 真實瀏覽器檢查（2026-11-20）

用 headless Chrome + DevTools protocol（腳本在 repo 外），Streamlit 1.67、寬 1400 px。每個操作後檢查：沒有 `stException`、伺服器沒有 traceback、圖和數字有更新。

| 頁面 | 操作 | 結果 |
|---|---|---|
| 總覽 | 開頁，三題的數字 | 都有顯示，沒有錯誤 |
| Dimuon | 標準分析四個區間各選一次 | 正常，χ²/ndf 和預設範圍／格數都跟著換 |
| Dimuon | 標準分析改 fit 範圍兩端、格數 | 正常 |
| Dimuon | 自訂單峰：Gaussian／Voigt／Crystal Ball，背景階數 0–3 | 正常，事件數和 χ²/ndf 有更新 |
| Dimuon | J/ψ 範圍縮到 3.5–3.55、格數 30／300、自訂範圍 95–99.4 | 中文 `st.error`（「Minuit 沒有收斂」），沒有 traceback；95–102（沒有峰）反而 fit 成功（峰高度接近 0，見下） |
| Dimuon | 兩個滑桿拉到同一點（寬度 0） | **問題**：訊息是「float division by zero」。已修：`helpers` 在 hi ≤ lo 時回傳「fit 範圍的寬度是 0…」，並加進 `tests/test_app_helpers.py` |
| H→ττ | 增加方法（E1、E3、E2）、全部取消、再加回 | 正常；全部取消顯示「請至少選一個方法」 |
| H→ττ | 換方法（含 REC、Fixed scaling、E3）、事件編號輸入、隨機挑 | 正常；輸入超出範圍的編號（99999）時畫面不變、沒有錯誤 |
| jets | 五個 channel、換 jet 編號、隨機 H→bb／light-quark | 正常 |
| jets | 換 working point 的模型（M0、M2、M4、M6）、增減要比較的模型（含全部取消） | 正常；全部取消顯示「請至少選一個模型」 |
| jets | threshold 0.00、0.57、0.97、1.00 | 正常；1.00 時 ε_s = ε_q = 0、背景排斥顯示 ∞ |
| 全部 | 直接開四個頁面的網址（`/`、`/dimuon_page`、`/ditau_page`、`/jets_page`）、重新整理 | 正常，側邊欄標題都是中文 |
| 全部 | 寬 1400 px、1000 px | 沒有橫向捲軸；1000 px 時 jets 的粒子表最後一欄（電荷）要在表格裡橫向捲動才看得到 |
| 全部 | 右上角 Deploy／選單 | 已用 `--client.toolbarMode minimal` 收起，瀏覽器裡確認 |

沒測到：拖曳滑桿（只用鍵盤事件）；「背景階數」下拉選單的選項列表（用過 0–3 的值，但沒有單獨列出選項）；手機寬度；瀏覽器上一頁／下一頁；兩個分頁同時開。

不屬於 app 的觀察（沒有改）：`dimuon.single_peak.fit_single_peak` 在完全沒有峰的範圍（Z 區間 95–102 GeV）也會「收斂」，不會丟錯，只是 fit 出一個很小的峰；`BinnedFit` 在 fit 失敗時 numpy 會在伺服器 log 印 RuntimeWarning（divide by zero），不影響畫面。
