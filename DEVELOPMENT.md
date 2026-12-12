# DEVELOPMENT：開發歷程

## 1. 題目從哪裡來

ColliderLab 的題目是陳凱風老師給我的三個練習作業。我加入老師的實驗室之後，老師給了三本 Jupyter notebook：Task 1 算 dimuon 的 invariant mass，Task 2 用 neural network 修正 H → ττ 的動量，Task 3 分辨 H → bb̄ 和輕夸克的 jet。2026 年 10 月我用 Claude 把三題做完，寫成三個解答 notebook，之後到 11 月 21 日又檢查、修改了幾輪。Term Project 是把這些作業重寫成一個有結構、有測試、有命令列和網頁介面的 Python 套件。

這個 project 是我指示 Claude 做的：作業階段的解答 notebook 是 Claude 寫的，Term Project 階段的套件、測試、介面、示範 notebook 和文件草稿也是。我做的是選題、決定做成什麼形式和哪些可以公開、給它限制、指定要查哪幾種錯、對結果提問，方向錯的時候更正它。分工的細節和我怎麼用 AI，寫在 [AI_USAGE.md](AI_USAGE.md)；這份文件講東西從哪裡來、做了哪些決定、過程和遇到的問題。

## 2. 來源：老師給的、作業階段加的、這個 project 加的

三個階段這樣分：

- 老師給的：三本原始 notebook（原封不動放在 `notebooks/original/`）和四個 ROOT 資料檔。
- 作業階段加的：2026 年 10 月到 11 月 18 日做作業時，照作業提示加進解答 notebook 的內容；11 月 21 日解答 notebook 又更新了一版，加了兩項（表中標「11-21」）。這三本解答 notebook 沒有放進 repo；它們的輸出存在 `tests/reference/`，是套件逐個數字比對的標準，`docs/dev/` 裡三個分析子套件的對照表也列了每個函數對應解答 notebook 的哪一格。
- 這個 project 加的：2026 年 11 月 19 日起，套件裡解答 notebook 沒有的部分。

| | 老師給的 | 作業階段加的 | 這個 project 加的 |
|---|---|---|---|
| Task 1 dimuon | 讀 ROOT，算兩個 μ 的能量和 invariant mass，畫整體和五個放大區間的直方圖；作業只要求做一張粒子表 | 用 `pdg` 套件讀 PDG 值；binned Poisson likelihood fit（Gaussian、Voigt、Crystal Ball 加寬 Gaussian）；8 個峰的質量、解析度、pull；J/ψ 尾巴的檢查；Z 換 fit 範圍的系統誤差 | 拆成 10 個模組，主要函數的 docstring 寫出它算的公式（和 README 式號的對照在 README 第 5 節的表）；`fit_single_peak`（任意範圍、三種峰形、自動決定起始值，給介面用）；`--region` 只跑單一區間 |
| Task 2 ditau | 讀 REC 和 GEN 動量，固定縮放，一層隱藏層的網路（6 → 64 → 2），Adam 加 MSE | 依 GEN 動量分組切 train、val、test；七個實驗 E0 到 E6；「完美回歸」的寬度下限；bootstrap 區間；兩個診斷（E3 的進步來自哪個輸入、E6 有沒有修正方向）；11-21：換 random seed 再訓練（E0 換 8 個 seed，E1 到 E6 各再訓練 2 次） | 拆成 11 個模組；`save_trained` 和 `load_trained`（介面不用重訓）；`--experiments`；`no_network_prior` 等診斷整理成函數；11-28 把換 seed 再訓練搬進套件 |
| Task 3 jets | 讀兩個 ROOT 檔，jet 影像（32 × 32），一層 CNN，ROC | 修正老師 notebook 的 AUC 算法；jet mass 和輕子兩個 baseline；五個 channel 的影像；整體特徵；最硬 10 個粒子的 MLP；Particle Flow Network；翻轉增強、early stopping；M0 到 M6；bootstrap 誤差；11-21：jet mass baseline 改成看離 H → bb̄ 質量峰多遠 | 拆成 13 個模組；`explore.py`（任意一個 jet 的影像、粒子表、各模型分數，和 threshold 對應的 ε_s、ε_q、background rejection，給介面用）；cache 要三個檔都在才讀；`--models`；11-28 改用新的 jet mass baseline |
| 共用 | 四個資料檔、三本原始 notebook | results 資料夾、JSON 結果檔的做法 | `kinematics.py`、`paths.py`、`cli.py`；Streamlit 介面（四頁）；三個示範 notebook；自動測試和 `tests/reference/`（解答 notebook 的輸出，驗收用）；README 的編號方程式和模組對照表 |

相對於老師給的 notebook，表裡後兩欄全部是新增的。這個 project 階段新增的是：

- 給介面用的兩個新功能：`fit_single_peak`、`jets/explore.py`（見表）；
- 四頁的 Streamlit 介面和 `python -m colliderlab` 命令列，以及只跑一部分的 `--region`、`--experiments`、`--skip-seeds`、`--models`（輸出寫到 `results/partial/`，不蓋掉完整結果）；
- ditau 的 `save_trained`、`load_trained`（介面不用重訓）；
- 195 個自動測試（快的 153 個、慢的 42 個），包括公式性質、toy 資料還原參數、和作業結果逐個數字比對。

分析方法本身（各種 fit、E1 到 E6、M1 到 M6、bootstrap、幾個診斷、換 seed）是做作業時加的，這個 project 把它們重寫成模組裡的函數，再用逐個數字比對確認結果和作業一樣（見第 5 節的 1）。

參考或沿用的現有東西：

- 老師的 notebook：資料讀法、能量和 invariant mass 的公式、固定縮放、`FCNet` 的結構（成為 E0）、`CNNet`（成為 M0）、`get_jet_image`（保留成 `get_jet_image_original`，拿來檢查快速版的影像對不對）。
- 套件：uproot、iminuit（MINUIT）、SciPy（`voigt_profile`、`crystalball`）、PyTorch、scikit-learn（`roc_auc_score`）、`pdg`、Streamlit、pytest。
- 方法：Crystal Ball 函數、Particle Flow Network（Komiske 等人）、jet image（de Oliveira 等人）、bootstrap（Efron），出處列在 README 第 6 節。程式是照這些方法和套件的文件重新寫的。

## 3. 功能規劃和做過的決定

2026-11-19 我請 Claude 開始做 Term Project。動手之前它問了我四個問題：個人做還是分組、三個解答 notebook 要整理成什麼形式、資料要不要放進 repo、文件用什麼語言。影響最大的是形式和資料。

形式那一題問的是只做套件、命令列和 notebook，還是再加一個互動介面（它提到評分標準要求說明主要模組和函數，而且要和物理公式對應）。我選了再加一個互動介面，所以最後有四塊：Python 套件、`python -m colliderlab` 命令列、三個示範 notebook、Streamlit 介面。

資料那一題，四個 .root 檔共約 50 MB。Claude 建議不放資料、附下載腳本，因為放進去等於把老師的資料再散布出去。我選了直接放進 repo，這樣拿到 repo 的人不用另外下載就能重現結果；老師的三本原始 notebook 我也決定一起放。

名字是我請 Claude 多列幾個候選，看過之後選了 colliderlab。文件和 docstring 用中文、專有名詞用英文，也是我選的。個人還是分組，COOL 上沒寫，先照個人做；12 月 10 日確認每個繳交區都是各自繳交，所以是我一個人做。

驗收標準是 Claude 提的：套件要重現解答 notebook 的每一個數字。這樣三題可以分給三個助手各移植一題，寫完用程式逐個數字比對，不用只靠讀程式判斷對不對。

公開之前我更正了用詞。初稿到處寫「專題課」「課程」，但這三題不是哪一門課的作業，是我加入陳凱風老師的實驗室之後老師給的功課；repo 裡相關的用詞都改了。

最後 repo 裡有這些東西：

- `colliderlab/` 套件：共用的 `kinematics`、`paths`、`cli`，三個子套件 `dimuon`、`ditau`、`jets`，和 Streamlit 介面 `app`（四頁）。
- `tests/`：自動測試，分成快的和慢的兩組。慢的要讀真實資料、重做完整分析或重訓網路，加 `-m slow` 才會跑。
- `notebooks/`：三個示範 notebook，各在一分鐘內跑完；`notebooks/original/` 是老師的三本原檔。
- `docs/dev/`：每個子套件的模組和函數對照表（三個分析子套件另外寫出每個函數算的公式和對應解答 notebook 的哪一格），審程式和寫 README 時用。
- `results/`：程式產生的圖和 JSON，也是逐數字比對的對象。

## 4. 開發過程

作業階段簡單說：10 月 9 日我把老師的三個 Colab 連結給 Claude，要它把三題全部做完，它寫了三個解答 notebook。Task 3 要訓練很久，所以我要求每個模型訓練完先存結果。10 月中到 11 月中我又要它做了幾輪檢查，看分析裡有沒有事先偷看答案（用了分析時不該知道的資訊）、循環論證、倒果為因，結果找到兩處理由寫錯：E6 其實沒有修正方向（第 5 節的 3），E3 的進步來自輸入多了兩顆 τ 合起來的 visible mass M_vis（README 4.2 節的第 3 點；[AI_USAGE.md](AI_USAGE.md) 3.2）。

Term Project 階段從 2026-11-19 開始，到目前分成八個工作階段：

1. 11-19 下午：我請 Claude 讀 COOL 上 Term Project 的要求，確認這三題可以當題目。接著它寫共用模組和三份規格，三個 Sonnet 助手各移植一題。Task 1 最快，十幾分鐘就做完，數字和解答 notebook 全部相同。中途我要關機，工作先寫成交接紀錄（第 5 節的 10）。
2. 11-19 晚上：重跑 ditau、續跑 jets 的重訓、跑全部測試、看結果圖；同時另一個助手寫 Streamlit 介面，再一個助手用真的瀏覽器操作檢查（第 5 節的 6）。
3. 11-19 深夜：另一家模型（Gemini）逐行審了全部程式兩輪，Claude 逐條對照原始碼決定採不採納；四張圖重新排版；讓部分執行不會蓋掉完整結果（第 5 節的 2）；Claude 寫了 README 初稿。
4. 11-20：三個示範 notebook；介面在真的瀏覽器裡實測；README 審閱（對照程式逐句核對、Gemini 審，並在副本裡故意放幾個錯，看審閱抓不抓得到，第 5 節的 7）。
5. 11-21：在乾淨的資料夾做全新下載測試；上傳前的整理（`.gitignore`、`requirements-lock.txt`，並把訓練紀錄檔裡的本機完整路徑改成相對位置）；查證參考文獻；Claude 起草這份文件和 AI_USAGE.md。它另外寫了一份帶我讀程式的導讀（不在 repo 裡），我讀過。
6. 11-28：跟上新版的解答 notebook，並整理文件和程式的寫法。經過見下面。
7. 12-10：我要 Claude 再看一次 COOL 上的要求，並確認老師的題目和解答 notebook 在 11-28 之後沒有變，然後上傳到 GitHub。上傳後發現 README 的式子在 GitHub 上顯示壞掉，改了寫法（第 5 節的 12）。
8. 12-11：我要它把要交的內容從頭再檢查一遍，找到文件和程式說明互相對不上的地方，都改了（第 5 節的 13）。

git 的紀錄從 2026-12-10 才開始。在那之前整個 project 沒有用 git，所以前六個階段沒有 commit 歷史，第一個 commit 就是當時已經做好的全部內容。`git init`、commit、push 是我請 Claude 操作的，repo 在 <https://github.com/hotungchang/colliderlab>。

### 11-28：跟上新版 notebook

11 月 21 日下午，套件已經做完之後，Claude 又把作業的解答 notebook 更新了一版。Task 2 加了換 random seed 再訓練：E0 換 8 個 seed，E1 到 E6 各再訓練 2 次。Task 3 的 jet mass baseline 改了算法，分數從質量本身改成離 H → bb̄ 質量峰多遠，也就是 -|m - m0|，m0 取 training set 裡 H → bb̄ jet 質量的中位數（約 120 GeV）；test AUC 從 0.704 變成 0.855。Task 1 只改了圖的字級和標籤位置。套件當時還停在舊版。

我問 Claude project 是不是要跟著更新到最新的版本。Claude 先用程式比對新舊 notebook 的原始碼，找出改了哪些地方，再派三個助手各更新一個子套件（Task 2、Task 3 用 Opus，Task 1 用 Sonnet），更新完再和新版 notebook 的結果逐個數字比對。Task 3 的結果檔和 notebook 的完全相同；Task 1 的 7 張圖和 notebook 的圖完全相同，數字也沒變。

Task 2 的網路全部從頭訓練了一次（包括換 seed 的那些），除了每次都會不同的訓練秒數，每個數字都和 notebook 相同。全部改完之後，快的和慢的測試各跑了一次，都通過。

同一天我也要 Claude 整理文件和程式的寫法。它先請另一家模型（Gemini）讀過、逐條給評語，再派助手把 README、DEVELOPMENT.md 和 AI_USAGE.md 的文字改寫得更直白，並把程式裡幾處太濃縮的寫法改掉，計算結果不變。

## 5. 遇到的困難和怎麼解決

### 1. 移植後怎麼知道結果一樣

驗收靠逐個數字比對，不是讀程式。這個做法第一次就有用：ditau 第一次完整跑完，除了每次本來就不同的訓練秒數，還有 5 個數字和解答 notebook 不同，追下去是助手移植 `no_network_prior` 時用錯了質量。改完重跑就全部對上。這個錯的細節寫在 [AI_USAGE.md](AI_USAGE.md) 第 5 節的 1。

### 2. 只跑一部分實驗的指令會當掉

`ditau --experiments E0 E3` 在畫 loss 曲線時丟出 `ValueError`，因為沒有 E4 到 E6 的曲線可畫。這條路徑平常沒人跑，是驗證時特地去跑才發現的。修法是沒有曲線時照樣畫一張空圖。

同一次還發現另一個問題：只跑一部分會把 `results/` 裡完整執行的圖和快取蓋掉。現在部分執行的輸出一律寫到 `results/partial/`，並加了測試：先放一份假的完整結果，執行前後比對其他檔案的雜湊，必須完全相同。

### 3. E6 其實沒有修正方向（作業階段）

作業的分析原本把 E6 寫成同時修正三個方向，所以 rms 最小。2026-11-16 我要 Claude 檢查有沒有 AI 常見的「倒果為因」，它重新訓練後發現網路幾乎沒有轉 τ 的方向：轉動角度的中位數只有 0.5 mrad，而 REC 和 GEN 的夾角中位數是 9.7 mrad；轉完之後比 REC 更接近 GEN 方向的 τ 只有 49.0%，和丟銅板差不多。這三個數字現在由套件算出，在 `results/task2_results.json` 的 `e6_direction`。E6 的進步其實來自「大小」那個 target 的定義改了，把方向改回 REC，rms 還是 4.48 GeV。Claude 因此在解答 notebook 加了一節專門分析方向。

### 4. E0 那一次的 rms 偏低、jet mass 的 AUC 被低估（作業階段，11-21 和 11-28 處理）

這兩個都不是數字算錯，而是數字代表什麼要講清楚。

E0 表上的 rms 是 15.9 GeV，但同一個設定換 8 個 seed 再訓練，rms 在 18.1 到 20.9 GeV，表上那次比其他都低。11 月 21 日版的解答 notebook 把換 seed 正式放進分析，E1 到 E6 也各多訓練 2 次：E3 三次都在 10.4 到 11.3 GeV，E5 在 6.6 到 6.9，E6 在 3.8 到 4.5。由此看得出 E0、E1、E2 之間分不出差別，E4 和 E3 重疊，而 E3、E5、E6 這三步的下降比換 seed 造成的變動大。這些結果 11-28 搬進了套件和結果檔。

jet mass 直接當分數時 AUC 是 0.704，但 jet mass 是一個有峰的量，H → bb̄ 的 jet 集中在峰附近。改成看離峰多遠（-|m - m0|，m0 是 training set 裡 H → bb̄ jet 質量的中位數）之後是 0.855。新版的解答 notebook 用的是這個定義，套件 11-28 也跟著改。

### 5. 老師 notebook 的 AUC 不是 AUC

作業階段發現老師 Task 3 notebook 的 AUC 算法有問題。我先後兩次要 Claude 確認這個錯是不是真的（10-18、11-05，第二次對照老師放在 Colab 上的原檔）；2026-11-14 又另外開了一個獨立的對話，根據實際的程式碼再確認一次，而且只回報、不改檔。結果是那段程式印出的是 accuracy 變數；它算的積分則是固定用 0.02 當間隔，套在 M0 上會得到 1.519，而 AUC 不可能超過 1。解答 notebook 和套件都改用 `roc_auc_score`。

### 6. 自動測試都過，真的瀏覽器還是看得到問題

Streamlit 的自動測試全過，但用 Chrome 實際操作還是找到 3 個排版問題，第二輪又找到一個：兩個滑桿拉到同一點時，畫面上出現英文的 "float division by zero"。現在改成中文說明，並加了測試。拖曳滑桿和手機寬度沒有測。

### 7. README 和程式不一致

README 初稿審閱時找到 11 處要改，例如歸一化的敘述和三條式子矛盾、固定縮放的比較方式不公平，以及 `requirements.txt` 少了 `pdg`（沒裝的話 PDG 數值和 reference 差 1e-7，逐數字測試會失敗）。都改了。

### 8. Task 1 的資料是真的還是模擬的

老師的 notebook 只說資料是為練習準備的。我 11 月 20 日不確定是不是真實資料，請 Claude 分析。它從檔案的特徵判斷很可能是 CMS 的真實資料：|η| 最大剛好 2.400，pT 下限隨 η 變，8 個峰加上連續背景，而且事件多的 J/ψ、Υ(1S)、Z 峰位比 PDG 低 0.1% 到 0.4%。後來我向老師確認，這是 CMS Open Data（真實的對撞資料），檔案是老師為這個練習準備的；哪一年、哪個資料集我沒有問到。

### 9. Z 峰比 PDG 低（只算統計誤差 9.5σ，含 fit 範圍誤差 5.8σ），原因沒有找到

J/ψ、Υ(1S)、Z 的 pull 分別是 -8.0、-5.4、-9.5。Z 把 fit 範圍的系統誤差算進去之後，仍然比 PDG 低 0.371 GeV（5.8σ）。可能是 μ 子的動量整體量得偏低，也可能是 μ 子放出光子造成低質量那側的尾巴，而 Υ 和 Z 的 fit 用的是對稱的形狀，但這些都沒有驗證。程式沒有為了湊 PDG 值去調整，README 的結論寫「不一致」。

### 10. 長時間的工作被關機打斷

第一個工作階段開始約 35 分鐘，我說要關機，而 Task 3 從頭重訓約 50 分鐘（9 個模型的訓練時間合計 48 分鐘），跑不完。Claude 先要助手寫交接紀錄：做到哪裡、哪些還沒驗證、接下來要跑的指令。jets 的 cache 是一個模型一組檔，`.json` 最後才寫，所以重跑時會跳過已經完成的，只訓練缺的。之後每個工作階段都從進度檔接手，九個模型全部重訓完，分數和原本逐位元相同。

### 11. 舊的比對腳本被清掉了

11-19、11-20 用的比對腳本和示範 notebook 的產生腳本放在暫存資料夾，11-28 要用時已經不在了。所以這次 Task 1、Task 3 直接比對結果檔和圖檔的雜湊，Task 2 的訓練秒數每次不同，就重寫了一個逐個數字比對的腳本；示範 notebook 則用一個小腳本重新執行。

### 12. README 的式子在 GitHub 上顯示壞掉（12-10）

上傳之後在 GitHub 上看 README，才發現三個問題：有編號的式子（原本用 `\tag`）排版壞掉；GitHub 不允許 `\operatorname`；行內式子旁邊是中文標點時，不會被辨識成數學式。改法是 24 條有編號的式子把 `\tag{n}` 改成 `\qquad (n)`，`\operatorname` 改成 `\mathrm`，行內式子全部換成 GitHub 另一種寫法（錢字號裡面再包一層反引號）。式子內容沒有變。之後每次改 README，都先用 GitHub 的 Markdown API 轉一次，確認每條式子都有被辨識（12-11 是 221 個）。

### 13. 交之前再查一遍，文件和程式說明有對不上的地方（12-11）

12-11 我要 Claude 把要交的內容從頭再檢查一遍。它派助手分別審三份文件和程式裡的文字，再派別的助手照審查結果修改，改完它自己逐處核對。找到的主要問題：README 有一處還把 E6 寫成修正三個方向，和這份文件第 5 節的 3 矛盾；README 漏寫 ψ(2S) 用的峰形；程式的註解指到 repo 裡沒有的 notebook 節號；`ditau --experiments` 打錯實驗名稱時要等讀完資料才報錯；loss 曲線圖的圖例對 M0 不正確；介面總覽頁把 Task 1 的真實資料寫成模擬資料。

都改了，計算結果沒有變：46 個改過的程式檔裡 38 個只動了說明文字，其餘 8 個逐一看過；dimuon、jets 重跑後結果檔不變，快的和慢的測試共 195 個重跑全部通過。

## 6. 已知的限制和還沒做的事

- H → ττ 樣本的質量幾乎全是 125 GeV（約 16 萬個事件只有 6 個偏離超過 1 GeV），所以網路可能只是學到這個先驗，用在別的質量會怎樣不知道。
- 表和圖用的都是 seed 2026 那一次訓練。Task 2 另外用別的 seed 重訓過（E0 八次、E1 到 E6 各兩次，第 5 節的 4），Task 3 的模型沒有換 seed 重訓。
- Z 峰偏低的原因沒有驗證（第 5 節的 9），Task 1 資料的年份和資料集不知道。
- 全新下載測試做過兩次，都在 Windows、Python 3.13、CPU 上。做法是在乾淨的資料夾建新的虛擬環境，照 README 安裝再跑。2026-11-21 那次是完整的：三個指令的結果和 `tests/reference/` 逐個數字相同（ditau 只有訓練秒數不同），快的和慢的測試全部通過。11-28 更新之後又做了一次簡化的：dimuon、jets 的結果和 `tests/reference/` 相同，ditau 只跑了 E0 和 E3 兩個實驗（結果相同），快的測試通過，三個示範 notebook 和介面都能跑；完整的 ditau 和慢的測試這次沒有在新環境重跑。2026-12-11 改了程式裡的說明文字和兩處輸入檢查之後，在開發環境把快的和慢的測試各跑了一次，195 個全部通過。兩次安裝到的 numpy、awkward、torch 都比開發時新一點，結果沒有變。其他作業系統沒有測過。
- 介面沒測拖曳滑桿和手機寬度。另外，短時間內連續改同一個控制項很多次（例如按住方向鍵調 threshold），前一次的圖還沒畫完下一次就開始，圖的字級和刻度有時會跑掉；原因是 matplotlib 的設定是整個程式共用的，這個沒有處理，重新整理頁面就會恢復。
- 影片還沒錄。
