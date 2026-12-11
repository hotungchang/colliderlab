# AI_USAGE：AI 使用紀錄

這個 project 的程式、測試、介面和示範 notebook 大部分是 AI 寫的。README、DEVELOPMENT.md 和這份文件，也是 Claude 先起草，11 月 28 日再由 Claude 改寫成現在的文字。我負責的是選題、決定形式和公開範圍、更正方向、要求檢查。

## 1. 用了哪些 AI 工具

| 工具 | 用在哪裡 | 階段 |
|---|---|---|
| Claude Code（Anthropic） | 主要工具：在終端機對話，它讀寫檔案、跑程式和測試；作業的解答 notebook 和 Term Project 的套件、測試、介面、notebook、文件草稿都是它寫的。寫套件用 Claude Mythos 5.2，11/19 讀 COOL 要求和學 Git 用 Claude Opus 5.5，11/28 用 Claude Fable 5.2，12/10 用 Claude Mythos 5.2，12/11 用 Claude Fable 5.2；作業階段的模型沒有逐一核對 | 兩個階段 |
| Claude 助手（主對話派出的 Claude 模型） | Sonnet 移植三個子套件、寫介面和示範 notebook、跑驗證和測試、用瀏覽器檢查介面、核對 README；11/28 Opus 更新 Task 2、3 並改寫文件和程式寫法，Sonnet 更新 Task 1。主對話寫規格、重跑確認、決定採不採納 | Term Project |
| Gemini 4（Google；Argon、Hydrogen、Neon） | 只審，不能改檔或執行指令（我電腦上的小工具把檔案送給它）。11/15、16 審作業的解答、說明文件和投影片；Term Project 逐行審全部程式兩輪、審 README；11/28 扮演助教指出哪裡像 AI 寫的 | 兩個階段 |
| agent-desktop | 讓 Claude 在我的螢幕上操作 VS Code，示範 Git 和 GitHub 的六課 | Term Project |

## 2. 誰做了什麼

| 工作 | 誰做的 | 我做的 |
|---|---|---|
| 選題 | 我決定用老師的 Task 1 到 3 | 11/19 要 Claude 確認符不符合 Term Project 的要求 |
| 三個作業的解答 notebook（作業階段） | Claude | 要它做完三題；要求每個模型訓練完先存結果；多輪要求檢查 |
| 形式、資料、語言、名字 | Claude 列選項，我選 | 加互動介面、資料放進 repo、中文加英文專有名詞、colliderlab；決定公開 |
| 程式由誰寫 | 我決定 | 沒有採用 Claude 讓我親手寫一部分的提議，程式由它寫 |
| `dimuon`、`ditau`、`jets` 三個子套件 | 各由一個 Sonnet 移植；主對話寫共用模組和規格並複查 | 我沒有親手寫程式 |
| 共用模組、命令列 | Claude | |
| 自動測試 | Sonnet 和 Claude | |
| 互動介面（Streamlit 四頁） | Sonnet 寫，另一個 Sonnet 用瀏覽器檢查 | |
| 三個示範 notebook | Sonnet（用產生腳本） | |
| 跟上 11/21 版的 notebook（11/28） | Claude 比對新舊 notebook，Opus 和 Sonnet 更新，Claude 比對結果 | 問要不要跟著更新 |
| 程式審閱 | Gemini 審，Claude 逐條決定採不採納 | |
| README 初稿 | Claude 起草，11/28 由 Claude 改寫 | 讀過 |
| README 審閱 | Sonnet 用程式核對，Gemini 審，Claude 決定怎麼改 | |
| 數值驗證 | Claude 和 Sonnet（寫比對腳本、重跑） | |
| 更正方向和用詞 | 我 | 三題是老師實驗室的功課，不是課程；學 Git 時要它一步步教，不要替我做 |
| 學 Git、GitHub、VS Code | Claude 示範，我看著學 | 看完六課；要求刪掉練習資料夾和練習 repo |
| DEVELOPMENT.md、AI_USAGE.md | Claude 起草，11/28 由 Claude 改寫 | 要求只寫方向和轉折、不逐字引用對話；11/28 要它處理太像 AI 的問題；兩份都讀過 |
| 一頁構想書（12/10、12/11；不在 repo 裡） | Claude 依 README 起草、排成一頁 PDF，逐項對過 README 和測試檔，並上傳到 COOL。12/11 Claude 把同一份文字做成 Word 檔，檢查我改過的版本，再重交一次 | 決定署名只寫學號和姓名；確定是一個人做；要它直接上傳。12/11 我在 Word 上改了說明題目來源的那一句，其餘維持 Claude 寫的原文 |
| `git init`、commit、push（12/10） | Claude 操作 | repo 的名字和公開是我之前決定的；要它直接做完 |
| 影片錄製 | 還沒做 | |

## 3. 重要的對話（摘要）

### 3.1 2026-10-09：三題作業做完

我把老師的三個 notebook 給 Claude 要它做完，並要求每個模型訓練完先存結果。它寫出三個解答 notebook。

### 3.2 2026-10-14 到 11-16：幾輪檢查

我要它檢查先見之明、循環論證、倒果為因。它重新訓練後發現兩處理由寫錯：E6 其實沒有修正方向，E3 的進步來自輸入多了可見質量；數字沒錯，說法改了，這兩個分析後來也放進套件（`input_test`、`direction_report`）。

### 3.3 2026-11-14：老師 notebook 的 AUC

我要它照程式碼重新確認老師 Task 3 notebook 的 AUC 算法，只回報、不改檔。它確認那段算的不是 AUC，之後改用 `roc_auc_score`（DEVELOPMENT.md 第 5 節的 5）。

### 3.4 2026-11-19：開工時的決定

我要它確認老師的三題符合 Term Project 的要求再開始。形式、資料、語言、名字由我從它列的選項裡選；它提議我親手寫一部分，我沒有採用。同一天它示範了 Git 的六課，因為當時打算上傳由我自己做。看完之後我沒有自己操作過 git，12 月 10 日改成請 Claude 直接做（3.9）。

### 3.5 2026-11-19 到 20：移植成套件、換另一家模型審

我只說繼續做，做法是 Claude 決定的：三個 Sonnet 各移植一題，以重現解答 notebook 的每個數字為標準，比對時抓到兩個錯（第 5 節的 1、2）。之後 Gemini 審程式，採納的都是說明、小 bug 和寫法，沒有一項改變計算結果；README 的審閱找到 11 處要改。

### 3.6 2026-11-20 到 21：更正用詞、確認資料來源

我更正它的用詞：三題是我加入陳凱風老師的實驗室後老師給的功課，不是課程作業。Task 1 的資料它判斷很可能是 CMS 的真實資料，建議我問老師；老師說是 CMS Open Data。

### 3.7 2026-11-21：全新下載測試和文件

我要求這份紀錄不逐字引用對話。Claude 在乾淨的資料夾照 README 重裝，數字相同、測試全過（DEVELOPMENT.md 第 6 節），接著起草兩份文件，另外寫了帶我讀程式的導讀（不在 repo 裡），我讀過。

### 3.8 2026-11-28：跟上新版 notebook，處理「太像 AI」

我問要不要跟上 11/21 版的解答 notebook；Claude 比對新舊 notebook，派三個助手更新，再逐個數字比對（DEVELOPMENT.md 第 4 節）。我也說 project 讀起來太像 AI 做的：它請 Gemini（Neon）扮演助教讀文件和 6 個程式檔（副本遮掉老師的名字和帳號），再派 Opus 改寫三份文件（事實不變），並把太濃縮的程式寫法改直白（例如 `importlib` 改成直接 import），計算結果一個位元都不變。

### 3.9 2026-12-10：構想書、清理、上傳

我要 Claude 再看一次 COOL，並確認老師的題目和我的解答 notebook 沒有變（題目、資料、結果檔的雜湊都和 repo 裡的相同）。之後我要它把剩下的事直接做完：它依 README 做了一頁構想書並上傳到 COOL，清掉不會上傳的暫存結果，做了 `git init`、commit 和 push。push 之後它在 GitHub 上檢查 README 的顯示，發現式子有兩種顯示不正常，改了寫法再 push 一次。

### 3.10 2026-12-11：構想書重交

我說構想書讀起來太像 AI 做的。Claude 改寫了比較短的一版，我看過之後覺得原本的比較好，要它把原本那份做成 Word 檔讓我自己改。我只改了第二節裡說明題目來源的那一句。Claude 檢查時指出同一句裡「題目」出現兩次，提議改成「這個題目來自我剛加入陳凱風教授實驗室時做的練習」，我同意，它改好後轉成 PDF 重新交到 COOL。構想書其餘的文字仍是 Claude 12/10 寫的。

## 4. 怎麼驗證 AI 的產出

- 逐個數字比對：三題的結果檔都和作業 notebook 相同，Task 2 只有訓練秒數不同（pytest 容許 1e-9 的相對誤差）；Task 3 九個模型（M0 到 M6，加上訓練較久的 M0L、M1L）從頭重訓，分數逐位元相同。11/28 更新後也比過（DEVELOPMENT.md 第 4 節）。
- 自動測試：分快、慢兩組。11/21 在當時最後一次改程式後全部通過；11/28 的那次和全新下載測試見 DEVELOPMENT.md 第 4、6 節。
- 另一家模型審程式：Gemini 逐行審兩輪，每一條 Claude 都對照原始碼確認，有爭議的實際執行。
- README：Sonnet 用程式核對表格和內文的數字、方程式、函數名、指令、路徑，都一致。Claude 在副本放 10 個錯給 Gemini，它抓到 9 個，漏掉的是兩個 arXiv 編號對調。
- 介面：用沒有視窗的 Chrome 實際操作，沒有 exception，修了 4 個問題。
- 參考文獻：README 第 6 節的論文用 Crossref、INSPIRE、arXiv 核對過作者、標題、卷期頁碼或報告編號，全部相符。
- 看圖：15 張結果圖由 Claude 逐張看過，4 張重新排版。`results/` 的圖我自己也打開看過。

## 5. AI 出過的錯，和怎麼抓到的

1. Sonnet 移植 ditau 的 `prior_only` 時用 REC 質量算可見質量，notebook 用 PDG 的 τ 質量；逐個數字比對時 5 個數字對不上才發現，改了 `no_network_prior` 後重跑相同。
2. Sonnet 寫的 `ditau --experiments E0 E3` 在畫圖時丟 `ValueError`，部分執行還會蓋掉完整結果；驗證時特地去跑才發現（DEVELOPMENT.md 第 5 節的 2）。
3. Claude 在作業分析裡把 E6 寫成「修正三個方向」，其實網路幾乎沒轉方向；我要求檢查「倒果為因」後，它重新訓練才抓到。
4. Gemini 說 Voigt 寬度趨近 0 會算出 NaN，Claude 實測回傳有限值（1.0798），沒有採納；它也把三個網路的參數個數各少算一組 bias（例如 578 算成 514）。
5. Gemini 審 README 時，11 處要改的一處都沒找到，還報了一個不是問題的問題，埋錯副本裡對調的那兩個 arXiv 編號它說「完全正確」；那 11 處是程式核對和交叉比對找到的。Claude 自己建議的一句措辭也太滿，後來改保守。
6. Claude 到處把老師的練習作業寫成「專題課」「課程」，是我更正的。
7. `jets` 把含我電腦使用者名稱的完整路徑寫進會上傳的 `results/task3_training_log.txt`；Sonnet 上傳前掃出來，改成相對位置，其他結果檔的雜湊沒變。

## 6. 我自己做的決定和問過的事

- 11/19：決定題目並要 Claude 確認可行；決定公開資料和老師的 notebook、名字、加互動介面；決定程式由 Claude 寫（3.4）。
- 11/14：要求重新確認老師 notebook 的 AUC，只回報、不改檔。作業階段要求幾輪檢查（3.2）。
- 11/20：問過 E6 的 rms 為什麼變小、網路為什麼不轉方向、多大的夾角算方向量錯。
- 更正 AI 把老師的練習作業寫成課程（3.6）。
- Task 1 是 CMS Open Data，是我向老師確認後在 11/21 告訴 Claude 的。
- 11/28：問要不要跟上新版 notebook，提出 project 太像 AI 的問題（3.8）。
- 到 12/10：README、DEVELOPMENT.md、這份文件、`results/` 的圖和導讀我都讀過、看過。程式和測試我沒有親手寫或改；git 我沒有自己操作，12/10 的上傳是我要 Claude 做的。
