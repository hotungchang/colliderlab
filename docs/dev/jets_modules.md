# jets 子套件（Task 3：H→bb fat jet 和輕夸克 jet 的分類）

來源：作業階段的解答 notebook（`Task3_solution`，沒有放進 repo；它的輸出存在 `tests/reference/`，是比對的標準）。「notebook cell」欄是那本 notebook 的 cell 編號。

## 模組、函數和公式

| 模組 | 函數 / class | 實作的公式或步驟 | notebook cell |
|---|---|---|---|
| `data.py` | `build_jet_data`、`load_jet_data` | 噴流方向 = 粒子動量總和；jmass = √(max(E² − \|j⃗\|², 0))；Δη、Δφ、ΔR；z = pT / jpt（用 `kinematics.py`） | 3 |
| `data.py` | `JetData`、`Split` | 資料容器：所有粒子的量（一個粒子一個數）和每個噴流的總量；train / val / test 的噴流編號 | 5、7 |
| `data.py` | `particle_charge`、`particle_type` | code → 電荷、粒子種類（0 光子、1 電子、2 μ、3 帶電強子、4 中性強子） | 3 |
| `data.py` | `split_jets` | 兩類各 permutation 一次、70/15/15 切分、再抽 M0 的小訓練集（亂數順序同 notebook） | 5, 21 |
| `physics.py` | `global_features` | 11 個整體特徵；girth = Σ z·ΔR | 9 |
| `physics.py` | `is_lepton`、`per_jet_sum` | 粒子是不是電子或 μ 子；對每個噴流把（加權的）粒子量加起來（例如光子個數） | 9 |
| `physics.py` | `lepton_score`、`standardize`、`lepton_fraction` | 輕子個數 + 10⁻³·最硬輕子 z；(x − μ_train)/σ_train | 9, 15 |
| `images.py` | `pixel`、`PixelMap`、`build_images` | 像素值 = Σ 落在該格的粒子權重（z 或 1），用 `np.bincount` | 11 |
| `images.py` | `get_jet_image_original`、`image_check_max_diff` | 原 notebook 的 `np.histogram2d` 版本，用來檢查快速版 | 11 |
| `images.py` | `box_fraction`、`mean_image` | ±0.4 方框內的 pT 比例；平均影像 | 11, 13 |
| `images.py` | `standard_channels` | 1 channel 和 5 channel 影像各 channel 的定義（粒子遮罩、權重） | 13、17 |
| `particles.py` | `sort_particles`、`particle_arrays`、`top_particles` | 照 pT 排序、最多 96 個粒子、13 個特徵；最硬 10 個粒子攤平 | 15 |
| `models.py` | `NotebookCNN`、`TagCNN`、`MLP`、`PFN` | PFN：score = F(Σᵢ Φ(粒子ᵢ)/50, 整體特徵) | 17 |
| `models.py` | `conv_bn` | Conv(3×3) → BatchNorm → ReLU 的小區塊（`TagCNN` 用） | 17 |
| `inputs.py` | `build_model_inputs`、`make_inputs`、`to_tensor` | 把影像、粒子表、整體特徵整理成各模型的輸入；`to_tensor` 把 numpy array 轉成 torch tensor（`make_inputs` 每個分支共用） | 15, 19 |
| `inputs.py` | `ModelInputs` | 各模型輸入 array 的容器（第一個維度都是噴流） | |
| `registry.py` | `MAIN_SPECS`、`LONG_SPECS`、`find_spec` | M0–M6、M0L、M1L 的設定表 | 21, 23 |
| `registry.py` | `ModelSpec` | 一個模型的完整設定（名稱、輸入、訓練參數）；`make_model()` 造出還沒訓練的網路 | 21、23 |
| `train.py` | `flip`、`predict`、`train_once`、`fit` | Adam + ReduceLROnPlateau + early stopping；cross-entropy；cache 讀寫；卡住就換 seed | 19 |
| `train.py` | `TrainContext`、`FitResult` | 訓練用的共同資料（輸入、標籤、切分、cache 資料夾、記錄函數）；一個模型的訓練結果 | 21 |
| `train.py` | `validation_loss`、`kept_val_auc`、`count_parameters` | validation 的 cross-entropy −mean(log p)；留下來那個 epoch 的 validation AUC；網路參數個數 | 21 |
| `train.py` | `make_config`、`cache_key`、`save_cache`、`load_from_cache`、`train_and_save` | cache（新功能）：存進 cache 的設定、檔名、寫入（M*.json 最後寫）、讀取；從頭訓練並寫 cache | 無 |
| `evaluate.py` | `auc_score`、`evaluate`、`accuracy` | AUC = P(s_signal > s_background) | 7 |
| `evaluate.py` | `bootstrap_indices`、`auc_error95` | 重抽 1,000 次，第 2.5–97.5 百分位範圍的一半 | 27 |
| `evaluate.py` | `roc_points`、`notebook_auc_formula` | ROC 點；原 notebook 的錯誤「AUC」公式（結果 1.52） | 23, 29 |
| `plots.py` | `plot_global_features`、`plot_average_images`、`plot_longer_training`、`plot_roc`、`plot_loss_curves`、`plot_jet` | 5 張圖（分佈、平均影像、訓練更久、ROC、loss 曲線）+ `plot_jet` | 9, 13, 23, 29, 31 |
| `pipeline.py` | `run`、`results_dict` | 串起整個分析、組出 task3_results.json | 21–33 |
| `pipeline.py` | `Prepared`、`Analysis`、`prepare` | 分析用的唯讀資料；分析結果；讀資料、切分、算特徵、影像、粒子表 | 21–33 |
| `pipeline.py` | `run_baselines`、`run_models`、`bootstrap_errors` | 只用噴流質量（分數 = −\|m − m0\|，m0 = train 裡 H→bb 噴流質量的中位數）、只用輕子的 AUC；訓練（或讀 cache）選到的模型；每個模型的 AUC 95% 誤差 | 9, 21–29 |
| `pipeline.py` | `compute_extras`、`best_by_validation`、`summary_lines` | 其他要存的數字（錯誤 AUC 公式、影像檢查…）；validation AUC 最高的網路；印出結果總表 | 27–33 |
| `pipeline.py` | `TrainingLog`、`copy_cache` | 訓練過程同時印在螢幕和寫進 task3_training_log.txt；只跑部分模型時把它們的 cache 複製到 partial/ | 無 |
| `explore.py` | `jet_image`、`jet_particles`、`load_model`、`score_jets`、`working_point` | 新功能（給 app）：ε_s、ε_q、背景排斥 1/ε_q | 無 |
| `explore.py` | `particle_range` | 噴流 jet_id 的粒子在粒子 array 裡的位置（jet_id 超出範圍丟 IndexError） | 無 |
| `cli.py` | `register`、`run`、`_run_and_save` | `python -m colliderlab jets`；`run` 決定輸出放哪（`--models` 時放 partial/），`_run_and_save` 跑分析、畫圖、存 JSON | 無 |

和建議的模組切分不同的地方：多了 `inputs.py`（輸入 tensor）、`registry.py`（模型設定表）、
`pipeline.py`（串接整個分析）。原因：`train.py` 和 `cli.py` 不要變得太長，而且 app 要用同一份輸入和設定來替任意噴流打分數。

## 老師的 notebook 原有的 vs 新增的

原有（Task3 notebook）：`get_jet_image`（單一噴流影像）、`NotebookCNN`、準確率式的「AUC」、ROC 的基本畫法。

新增：改用 `roc_auc_score`；固定 70/15/15 切分；噴流質量和輕子 baseline；快速影像（`bincount`）和 5 個 channel；
整體特徵；粒子列表、最硬 10 個粒子、PFN；TagCNN、翻轉增強、early stopping、dead network 偵測、模型 cache；
「訓練更久」實驗（M0L、M1L）；AUC 的 bootstrap 誤差。

## 指令和時間

    python -m colliderlab jets                  # 全部模型，有 cache 就讀：約 1–2 分鐘（載資料和建影像約 20 秒，bootstrap 約 30 秒）
    python -m colliderlab jets --models M2 M6   # 只跑這兩個；輸出寫到 results/partial/（要用的 cache 會從 results/task3_cache/ 複製過去再讀），不動 results/ 裡完整執行的檔案
    python -m colliderlab jets --retrain        # 不讀 cache，全部重訓：約 40–60 分鐘（CPU 12 核）
    pytest                                      # 快速測試，約 20 秒
    pytest -m slow                              # 和 tests/reference 比對（讀 cache），約 2–4 分鐘

cache 放在 `results/task3_cache/`（把 `tests/reference/task3_cache/` 複製過去就能直接用）。
