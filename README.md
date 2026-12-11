# ColliderLab

我的「計算機程式」課 Term Project：用 Python 分析三組對撞機的資料，從衰變產物的動量推回原本產生了什麼粒子。

高能物理實驗（例如 CERN 的 LHC）看不到 Higgs、Z、J/ψ 這些粒子本身，它們一產生就衰變，偵測器只量得到衰變產物的動量。ColliderLab 把「從動量反推產生了什麼粒子」這件事裡的三個問題寫成一個 Python 套件，另外有命令列工具、瀏覽器互動介面、示範 notebook 和自動測試。

![dimuon 質量譜](results/task1_spectrum.png)

10 萬對 μ 子（一正一負）的 invariant mass 譜。每一個峰都是一種會衰變成兩個 μ 子的粒子。

另外兩份文件：[DEVELOPMENT.md](DEVELOPMENT.md) 寫開發歷程，以及哪些來自老師給的作業、哪些是我加的；[AI_USAGE.md](AI_USAGE.md) 寫 AI 的使用紀錄。

---

## 1. 程式功能與目的

### 要解決的問題

第一題是量粒子的質量。資料是 10 萬對 μ 子的動量，每一對算出 invariant mass 之後，質量譜上會出現好幾個共振峰。程式對其中 8 個峰（ω、φ、J/ψ、ψ(2S)、Υ(1S)、Υ(2S)、Υ(3S)、Z）做 binned Poisson likelihood fit，量出每個峰的質量和寬度，再和 Particle Data Group（PDG）的公認值比。這部分在子套件 `dimuon`。

第二題是 H → ττ。τ 衰變時 neutrino 帶走一部分能量，偵測器看不到，所以直接算出來的 Higgs 質量偏低又很寬（平均 78 GeV，真值是 125 GeV）。`ditau` 用 neural network 做回歸，學「量到的 τ 動量 → 真正的 τ 動量」，修正之後再算質量。

第三題是分辨 jet 從哪裡來。夸克飛出去後會變成一束往同一方向的粒子，叫 jet。高動量的 H → bb̄ 會變成一個大的 fat jet，外觀和一般輕夸克的 jet 很像。`jets` 把 jet 畫成影像交給 CNN，或把粒子列表交給 Particle Flow Network，做二元分類。

三個問題的資料和原始題目來自陳凱風老師給我的三個練習作業（Jupyter notebook）：我加入老師的實驗室之後，老師出了這三題讓我練習粒子物理的資料分析。這個 project 把這三題的解答 notebook 改寫成一個 Python 套件，並加上原本沒有的功能。解答 notebook（`Task1/2/3_solution`）沒有放進 repo，它們的輸出存在 `tests/reference/`，是比對的標準。哪些是老師給的、哪些是我做的，寫在 [DEVELOPMENT.md](DEVELOPMENT.md)。

### 主要功能

- Python 套件 `colliderlab`，依物理原理分模組，函數和第 2 節的公式對得起來（對照在[第 5 節](#5-程式架構說明)）。
- 命令列：`python -m colliderlab dimuon`（或 `ditau`、`jets`），一行指令重現那一題全部的圖和數字。
- 瀏覽器裡的互動介面（Streamlit），用 `python -m colliderlab app` 打開。可以自己選質量範圍和峰的形狀即時做 fit，比較各個回歸模型修正前後的質量分佈，或逐一看 jet 的影像、粒子組成和分類器的分數，拖門檻看 signal efficiency 和 background rejection 怎麼變。
- 三個示範 notebook（`notebooks/01_dimuon.ipynb`、`02_ditau.ipynb`、`03_jets.ipynb`），一步一步呼叫套件的函數，每個都在一分鐘內跑完。
- pytest 自動測試：檢查公式的性質（例如 invariant mass 在 Lorentz boost 下不變）、對已知答案的 toy 資料做 fit 能還原參數，以及改寫後的程式和解答 notebook 的數字相同。

---

## 2. 主要原理與理論依據

全部用自然單位（c = 1），能量、動量、質量的單位都是 GeV。座標的 z 軸沿著 beam，x-y 是垂直 beam 的平面。

### 2.1 共用：four-momentum 和 invariant mass

偵測器量到每個粒子的動量 $`\vec p = (p_x, p_y, p_z)`$。知道粒子的質量 $`m`$ 就能算能量：

```math
E = \sqrt{|\vec p|^2 + m^2} \qquad (1)
```

兩個粒子如果來自同一個母粒子的衰變，它們合起來的 invariant mass 就是母粒子的質量：

```math
M = \sqrt{(E_1 + E_2)^2 - |\vec p_1 + \vec p_2|^2} \qquad (2)
```

$`E_1, E_2`$ 是兩個粒子的能量，$`\vec p_1, \vec p_2`$ 是動量。$`M`$ 是 Lorentz invariant：不管母粒子飛多快、往哪飛，算出來都一樣，所以可以拿來認粒子。

描述方向用的量：

```math
p_T = \sqrt{p_x^2 + p_y^2}, \qquad \phi = \mathrm{atan2}(p_y, p_x), \qquad \eta = \mathrm{artanh}\,\frac{p_z}{|\vec p|} = -\ln\tan\frac{\theta}{2} \qquad (3)
```

$`p_T`$ 是 transverse momentum（垂直 beam 的動量大小），$`\phi`$ 是繞 beam 軸的角度，$`\eta`$ 是 pseudorapidity，$`\theta`$ 是和 beam 軸的夾角。兩個方向之間的距離：

```math
\Delta R = \sqrt{\Delta\eta^2 + \Delta\phi^2} \qquad (4)
```

其中 $`\Delta\phi`$ 要先摺回 $`[-\pi, \pi)`$。

### 2.2 dimuon：共振峰的 binned Poisson likelihood fit

質量譜上的峰不是每個都長一樣。有的粒子本身很窄，看到的寬度全是偵測器造成的；有的粒子本身就有寬度；J/ψ 這種事件很多的峰，還看得出 μ 子放出光子造成的尾巴。所以每個峰要選合適的函數，加上背景，一起對資料做 fit。

#### 峰的形狀

質量譜上，一個粒子看起來是一個訊號峰疊在平滑的背景上。下面 $`x`$ 是 invariant mass，$`m`$ 是峰的位置，$`\sigma`$ 是偵測器的解析度。式 (5)(6)(7) 的 $`G`$、$`V`$、$`\mathrm{CB}`$ 對 $`x`$ 的積分都是 1，乘上事件數 $`N`$ 才是有 $`N`$ 個事件的峰。

Gaussian 用在粒子本身的寬度遠小於解析度的時候，也就是 Υ(1S)、Υ(2S)、Υ(3S) 三個峰：

```math
G(x; m, \sigma) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left[-\frac{(x-m)^2}{2\sigma^2}\right] \qquad (5)
```

Voigt 用在 ω、φ、Z。粒子壽命很短時，質量本身就有一個 Breit-Wigner 分佈，全寬 $`\Gamma`$（自然寬度）；偵測器再把它抹成 Gaussian。兩個的 convolution 就是 Voigt：

```math
V(x; m, \sigma, \Gamma) = \int_{-\infty}^{\infty} \frac{1}{\pi}\,\frac{\Gamma/2}{(x' - m)^2 + (\Gamma/2)^2}\; G(x - x'; 0, \sigma)\, dx' \qquad (6)
```

ω、φ、Z 的 $`\Gamma`$ 固定用 PDG 的值，不當成 fit 的參數。

Crystal Ball 用在 J/ψ、ψ(2S)。μ 子放出光子時，算出來的質量會偏低，峰的左邊多一條尾巴。令 $`z = (x - m)/\sigma`$：

```math
\mathrm{CB}(x; m, \sigma, \alpha, n) \propto
\begin{cases}
\exp(-z^2/2), & z > -\alpha \\[4pt]
\left(\dfrac{n}{\alpha}\right)^{n} \exp(-\alpha^2/2)\,\left(\dfrac{n}{\alpha} - \alpha - z\right)^{-n}, & z \le -\alpha
\end{cases} \qquad (7)
```

$`\alpha`$ 是 Gaussian 核心接到 power-law 尾巴的位置（以 $`\sigma`$ 為單位），$`n`$ 是尾巴的指數；前面再乘一個常數，讓它對 $`x`$ 的積分等於 1。這個常數要存在，需要 $`\alpha > 0`$ 而且 $`n > 1`$：$`n \le 1`$ 時尾巴掉得太慢，積分會發散。

J/ψ 和 ψ(2S) 實際用的是 Crystal Ball 加一個同中心、較寬的 Gaussian，$`f_2`$ 是寬 Gaussian 的比例，$`k_2`$ 是它的寬度相對核心的倍數：

```math
s(x) = N\left[(1 - f_2)\,\mathrm{CB}(x; m, \sigma, \alpha, n) + f_2\, G(x; m, k_2\sigma)\right] \qquad (8)
```

兩個峰共用 $`\alpha`$、$`n`$、$`f_2`$、$`k_2`$；ψ(2S) 的 $`\sigma`$ 是 J/ψ 的 $`\sigma`$ 乘上兩者的質量比。

背景用指數裡放多項式，一定是正的；$`t`$ 把 fit 範圍 $`[\mathrm{lo}, \mathrm{hi}]`$ 換到 $`[-1, 1]`$，讓各階係數 $`c_k`$ 大小差不多：

```math
b(x) = \exp\left(c_0 + c_1 t + c_2 t^2 + \dots\right), \qquad t = \frac{2x - \mathrm{lo} - \mathrm{hi}}{\mathrm{hi} - \mathrm{lo}} \qquad (9)
```

#### 怎麼 fit

把質量範圍分成很多格，第 $`i`$ 格的中心是 $`x_i`$、寬 $`\Delta x`$、有 $`n_i`$ 個事件。模型 $`f(x; \theta)`$（所有訊號峰加背景，$`\theta`$ 是全部參數）預測這一格有

```math
\mu_i(\theta) = f(x_i; \theta)\,\Delta x \qquad (10)
```

個事件。每格的事件數服從 Poisson 分佈，所以最小化 Poisson deviance：

```math
D(\theta) = 2\sum_i \left[\mu_i - n_i + n_i \ln\frac{n_i}{\mu_i}\right] \qquad (11)
```

質量譜兩端常有空的格子。$`n_i = 0`$ 時 $`n_i \ln(n_i/\mu_i)`$ 取極限值 0，那一格只貢獻 $`2\mu_i`$。

$`D`$ 和 $`-2\ln L`$（$`L`$ 是 likelihood）只差一個和 $`\theta`$ 無關的常數。最小化用 MINUIT 的 MIGRAD；誤差用 HESSE，由 $`D`$ 在最小值的二階微分得到 covariance matrix $`C`$，$`D`$ 比最小值多 1 的地方就是 1σ。

$`D/\mathrm{ndf} \approx 1`$ 表示模型描述得了資料（ndf = 格數 - 自由參數數）。fit 圖的標題和互動介面上寫的 `Poisson χ²/ndf`，就是這裡的 $`D/\mathrm{ndf}`$。

fit 完還要知道範圍內有多少訊號事件。Crystal Ball 和 Voigt 的尾巴會伸到 fit 範圍外，所以範圍內的訊號數要另外積分，誤差用 covariance 傳遞。這裡的 $`s(x)`$ 指某一個峰的訊號項：Υ 三個峰是式 (5) 乘 $`N`$，ω、φ、Z 是式 (6) 乘 $`N`$，J/ψ 和 ψ(2S) 是式 (8)：

```math
S = \int_{\mathrm{lo}}^{\mathrm{hi}} s(x)\,dx, \qquad \sigma_S^2 = \vec g^{\,T} C\, \vec g, \qquad g_j = \frac{\partial S}{\partial \theta_j} \qquad (12)
```

$`g_j`$ 用中央差分算。

最後和 PDG 比。$`m_\mathrm{fit} \pm \delta m_\mathrm{fit}`$ 是 fit 的峰位和統計誤差：

```math
\mathrm{pull} = \frac{m_\mathrm{fit} - m_\mathrm{PDG}}{\delta m_\mathrm{fit}} \qquad (13)
```

Z 的峰另外換 5 個 fit 範圍重做，把峰位的變動當成系統誤差：$`\delta_\mathrm{syst} = (m_\mathrm{max} - m_\mathrm{min})/2`$，總誤差 $`\sqrt{\delta m_\mathrm{fit}^2 + \delta_\mathrm{syst}^2}`$。

### 2.3 ditau：用 neural network 修正 τ 的動量

τ 衰變時 neutrino 偵測不到，量到的（REC）動量 $`\vec p^{\,\mathrm{rec}}`$ 比真正的（GEN）動量 $`\vec p^{\,\mathrm{gen}}`$ 小，用式 (2) 算的 $`M(\tau\tau)`$ 就偏低。麻煩的是 neutrino 帶走多少每個事件都不一樣，乘一個固定的常數補不回來。這個固定縮放是 4.2 節的對照組，每顆 τ 各一個常數，用 training set 算：

```math
\vec p_i^{\,\mathrm{corr}} = \lambda_i\,\vec p_i^{\,\mathrm{rec}}, \qquad \lambda_i = \frac{\langle|\vec p_i^{\,\mathrm{gen}}|\rangle_\mathrm{train}}{\langle|\vec p_i^{\,\mathrm{rec}}|\rangle_\mathrm{train}}
```

$`i = 1, 2`$ 是兩顆 τ，$`\langle\cdot\rangle_\mathrm{train}`$ 是 training set 的平均；算出來兩個都約 1.64。

模擬資料裡兩種動量都有，所以可以訓練網路：輸入 REC 的量，輸出一個修正，讓修正後的動量接近 GEN。固定縮放和網路用修正後的動量算質量時，τ 的質量都用 PDG 值（式 (1)）。

4.2 節比較了 7 種設定，代號 E0 到 E6。E0 是老師 notebook 原本的網路，E1 到 E6 一步一步改輸入、網路和目標。

網路用 multilayer perceptron（MLP）。一層是 $`\vec h = a(W\vec x + \vec b)`$，$`W`$、$`\vec b`$ 是要學的權重，$`a`$ 是 activation（ReLU 或 SiLU）。輸入和目標先用 training set 的平均 $`\bar x`$ 和標準差 $`\sigma_x`$ 標準化，$`x' = (x - \bar x)/\sigma_x`$（E0 照老師的 notebook，沒有標準化）。訓練是最小化 mean squared error：

```math
\mathcal{L} = \frac{1}{N d}\sum_{k=1}^{N}\sum_{j=1}^{d} \left(\hat y_{kj} - y_{kj}\right)^2 \qquad (14)
```

$`\hat y_{kj}`$ 是網路對第 $`k`$ 個事件的第 $`j`$ 個輸出，$`y_{kj}`$ 是對應的目標，$`N`$ 是事件數，$`d`$ 是輸出的個數（只修動量大小時 $`d = 2`$，用式 (16) 的三個目標時 $`d = 6`$）。

#### 要網路學什麼

試了三種目標，每顆 τ 各一組：

```math
t^\mathrm{ratio} = \frac{|\vec p^{\,\mathrm{gen}}|}{|\vec p^{\,\mathrm{rec}}|}, \qquad
t^\mathrm{log} = \ln\frac{|\vec p^{\,\mathrm{gen}}|}{|\vec p^{\,\mathrm{rec}}|} \qquad (15)
```

這兩種只修動量的大小，方向沿用 REC：$`\vec p^{\,\mathrm{corr}} = t^\mathrm{ratio}\,\vec p^{\,\mathrm{rec}}`$ 或 $`e^{t^\mathrm{log}}\,\vec p^{\,\mathrm{rec}}`$。

第三種的目標也包含方向（網路實際上幾乎沒有改方向，見 4.2 節）。先在 REC τ 上建三個互相垂直的單位向量 $`\hat u = \vec p^{\,\mathrm{rec}}/|\vec p^{\,\mathrm{rec}}|`$、$`\hat e_1 = (-\hat u_y, \hat u_x, 0)/\sqrt{\hat u_x^2 + \hat u_y^2}`$、$`\hat e_2 = \hat u \times \hat e_1`$，目標是

```math
t_0 = \ln\frac{\vec p^{\,\mathrm{gen}}\cdot\hat u}{|\vec p^{\,\mathrm{rec}}|}, \qquad
t_1 = \frac{\vec p^{\,\mathrm{gen}}\cdot\hat e_1}{\vec p^{\,\mathrm{gen}}\cdot\hat u}, \qquad
t_2 = \frac{\vec p^{\,\mathrm{gen}}\cdot\hat e_2}{\vec p^{\,\mathrm{gen}}\cdot\hat u} \qquad (16)
```

還原成動量：

```math
\vec p^{\,\mathrm{corr}} = |\vec p^{\,\mathrm{rec}}|\, e^{t_0} \left(\hat u + t_1\hat e_1 + t_2\hat e_2\right) \qquad (17)
```

訓練時這組目標有限制範圍：$`t_1`$、$`t_2`$ 夾在 $`\pm 0.1`$ 之間，$`\vec p^{\,\mathrm{gen}}\cdot\hat u`$ 最小當成 $`0.1\,|\vec p^{\,\mathrm{gen}}|`$。約 2.5% 的訓練事件有一顆 τ 的 REC 方向和 GEN 差很多，不限制的話它們會主導 loss。

#### 寬度怎麼量

修正後每個事件用式 (2) 算 $`M(\tau\tau)`$，看分佈有多窄：

```math
\mathrm{rms} = \sqrt{\frac{1}{N}\sum_k \left(M_k - \bar M\right)^2}, \qquad \sigma_{68} = \frac{q_{84} - q_{16}}{2} \qquad (18)
```

$`\bar M`$ 是平均，$`q_{16}`$、$`q_{84}`$ 是第 16、84 百分位數。rms 就是標準差（粒子物理習慣叫 rms），很受少數離群事件影響；$`\sigma_{68}`$ 只看中間 68% 的事件。

統計誤差用 bootstrap：從 test set 的 $`N`$ 個事件重抽 $`N`$ 個（可重複），重算 rms 和 $`\sigma_{68}`$，做 1,000 次，這 1,000 個值的第 2.5 和第 97.5 百分位數 $`[q_{2.5}, q_{97.5}]`$ 就是 95% 區間。所有方法用同一組重抽，兩個方法的差可以直接比。bootstrap 只反映 test set 有限造成的誤差；網路訓練本身的隨機性要換 random seed 重新訓練才看得到，4.2 節有做。

### 2.4 jets：H → bb̄ 和輕夸克 jet 的分類

兩類 jet 都是幾十個粒子擠在一個小角度範圍裡。H → bb̄ 的 jet 是 b 和 b̄ 兩個 quark 合在一起，粒子的分佈和單一輕夸克的 jet 不太一樣，但這個差別很難只用一兩個數字抓住，所以把整個 jet 交給網路看。交給網路的方式有兩種：畫成影像，或直接給粒子列表。

#### jet 影像

jet 的動量 $`\vec p_J`$ 是所有粒子動量的和，方向 $`(\eta_J, \phi_J)`$。第 $`i`$ 個粒子的相對位置和 $`p_T`$ 比例：

```math
\Delta\eta_i = \eta_i - \eta_J, \qquad \Delta\phi_i = \phi_i - \phi_J, \qquad z_i = \frac{p_{T,i}}{p_{T,J}} \qquad (19)
```

$`\Delta\phi_i`$ 和式 (4) 一樣，先摺回 $`[-\pi, \pi)`$，所以 jet 落在 $`\phi = \pm\pi`$ 附近也不會被切開。把 $`\Delta\eta, \Delta\phi \in [-0.4, 0.4]`$ 的方框切成 32 × 32 格，像素 $`(a, b)`$ 的值是落在那一格的粒子的權重總和：

```math
I_{ab} = \sum_{i \,\in\, \text{像素}(a,b)} w_i \qquad (20)
```

$`w_i = z_i`$ 就是「$`p_T`$ 的分佈圖」。也做了 5 個 channel 的版本：帶電強子、光子、中性強子、輕子各一張（$`w_i = z_i`$，只算那一種粒子），加上帶電粒子個數（$`w_i = 1`$）。

另外算了 11 個 jet 的整體特徵給網路，例如 jet mass $`m_J = \sqrt{E_J^2 - |\vec p_J|^2}`$（$`E_J = \sum_i |\vec p_i|`$，把每個粒子當成沒有質量）和 girth $`= \sum_i z_i\,\Delta R_i`$（$`\Delta R_i`$ 是粒子 $`i`$ 到 jet 軸的距離，式 (4)）。

#### 分類器

4.3 節比較了 7 個網路，代號 M0 到 M6：M0 是老師 notebook 的 CNN（只用 14k 個 jet 訓練），M1 是同一個 CNN 用全部的 training set，M2 是較深的 CNN，M3 是 M2 改用 5 個 channel 的影像，M4 是 M3 再加 11 個整體特徵，M5 是 MLP，M6 是 Particle Flow Network。這 7 個網路分成三類：

- CNN：把影像當圖片，用 3 × 3 的 convolution 找局部圖樣。一層 convolution 的輸出是 $`O_{ab} = \sum_{c}\sum_{u,v=-1}^{1} K_{c,uv}\, I_{c,\,a+u,\,b+v}`$，$`c`$ 是輸入的 channel，$`K`$ 是要學的 3 × 3 權重，同一組 $`K`$ 掃過整張影像（影像外的格子當 0）。M0、M1 的 convolution 再加一個 bias 後接 ReLU；M2 到 M4 不加 bias，先做 batch normalization 再接 ReLU。M2 到 M4 訓練時把影像隨機翻轉（$`\Delta\eta \to -\Delta\eta`$、$`\Delta\phi \to -\Delta\phi`$，各一半機率），當作資料增強。
- MLP：只拿 $`p_T`$ 最大（粒子物理說「最硬」）的 10 個粒子，攤平成一個向量。
- Particle Flow Network（PFN）：把 jet 當成「一堆粒子」。每個粒子的特徵 $`\vec x_i`$ 先通過同一個小網路 $`\Phi`$，全部加起來，和整體特徵 $`\vec g`$ 一起通過網路 $`F`$：

```math
\text{logits} = F\left(\frac{1}{50}\sum_{i} \Phi(\vec x_i),\ \vec g\right) \qquad (21)
```

加法和粒子的排列順序無關，所以網路不用管粒子怎麼排。除以 50 只是讓數值大小適中。

每個網路輸出兩個數 $`(\ell_0, \ell_1)`$（logits），用 softmax 轉成「是 H → bb̄」的機率，訓練時最小化 cross-entropy：

```math
p = \frac{e^{\ell_1}}{e^{\ell_0} + e^{\ell_1}}, \qquad
\mathcal{L} = -\frac{1}{N}\sum_{k=1}^{N} \left[y_k \ln p_k + (1 - y_k)\ln(1 - p_k)\right] \qquad (22)
```

$`y_k = 1`$ 是 H → bb̄（signal），$`y_k = 0`$ 是輕夸克（background）。

為了知道網路比簡單的判斷好多少，另外有兩個不用網路的分數當對照。一個只看 jet mass：H → bb̄ 的 jet mass 集中在一個峰附近，輕夸克的 jet 在峰的兩邊都有，所以分數取離峰多遠，$`-|m_J - m_0|`$，越接近峰分數越高；$`m_0`$ 是 training set 裡 H → bb̄ jet 質量的中位數（約 120 GeV）。

另一個只看輕子：分數是 $`n_e + n_\mu + 0.001\, z_\ell`$，$`n_e`$、$`n_\mu`$ 是 jet 裡電子和 μ 子的個數，$`z_\ell`$ 是最硬那顆輕子的 $`p_T`$ 比例（式 (19) 的 $`z_i`$，沒有輕子時是 0）。$`z_\ell`$ 不會超過 1，所以它只在輕子個數一樣時決定高低。

#### 評估

訂一個門檻 $`t`$，分數 $`p > t`$ 的判成 signal：

```math
\varepsilon_s(t) = \frac{\text{分數} > t \text{ 的 signal 數}}{\text{signal 總數}}, \qquad
\varepsilon_q(t) = \frac{\text{分數} > t \text{ 的 background 數}}{\text{background 總數}} \qquad (23)
```

下標 q 指輕夸克（quark）。$`t`$ 從大到小掃過去，$`(\varepsilon_q, \varepsilon_s)`$ 畫出來的就是 ROC 曲線。它下面的面積

```math
\mathrm{AUC} = \int_0^1 \varepsilon_s\, d\varepsilon_q = P\left(p_\text{signal} > p_\text{background}\right) \qquad (24)
```

也等於「隨機各挑一個 signal 和 background，signal 分數比較高」的機率：亂猜是 0.5，完美是 1。$`1/\varepsilon_q`$ 叫 background rejection。AUC 的誤差一樣用 bootstrap：test set 重抽 1,000 次、每次重算 AUC，報告的誤差是 95% 區間的一半，$`\delta_\mathrm{AUC} = (q_{97.5} - q_{2.5})/2`$。

---

## 3. 安裝與使用方式

### 環境

- Python 3.11 以上。只在 Windows 11、Python 3.13 上測過（開發和兩次全新安裝測試），macOS、Linux 沒有測過。不需要 GPU，全部在 CPU 上跑。
- 套件列在 `requirements.txt`：NumPy、SciPy、Matplotlib、uproot（讀 ROOT 檔）和它需要的 awkward、iminuit（MINUIT）、pdg（PDG 的粒子數值）、PyTorch、scikit-learn、Streamlit、pytest、JupyterLab。

### 安裝

```text
git clone https://github.com/hotungchang/colliderlab.git
cd colliderlab
python -m venv .venv
.venv\Scripts\activate    # macOS / Linux：source .venv/bin/activate
pip install -r requirements.txt
```

`.venv\Scripts\activate` 是 Windows 命令提示字元的寫法。PowerShell 用 `.venv\Scripts\Activate.ps1`，如果被執行原則（execution policy）擋下，先執行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`（只對目前這個視窗有效）；Git Bash 用 `source .venv/Scripts/activate`。

兩次全新安裝測試裡，`pip install -r requirements.txt` 分別花了 8 分 15 秒和 5 分 42 秒。

`requirements.txt` 只寫最低版本，`requirements-lock.txt` 是開發時實際安裝的確切版本。兩組版本都跑過，和解答 notebook 的比對結果一樣：lock 檔的版本就是開發時用的環境；照 `requirements.txt` 全新安裝時，numpy、awkward、torch 裝到比 lock 檔新的版本。以後的新版本如果讓結果在最後幾位不一樣，`pytest -m slow` 會報出來；要完全重現，改用 `pip install -r requirements-lock.txt`。

資料（四個 ROOT 檔，共約 50 MB）和訓練好的網路已經放在 repo 裡，不用另外下載。下面的指令都在 repo 最上層執行。

### 命令列

| 指令 | 做什麼 | 時間（我的筆電） |
|---|---|---|
| `python -m colliderlab dimuon` | 全部的 fit，存 7 張圖和 `results/task1_results.json`，印出結果表 | 約 20 秒 |
| `python -m colliderlab dimuon --region z` | 只做一個區間（`omega_phi`、`charmonium`、`upsilon`、`z`） | 約 7 秒 |
| `python -m colliderlab ditau` | 訓練 E0 到 E6 七個回歸網路、做分析（包括換 random seed 再訓練），存 3 張圖和 `results/task2_results.json` | 約 25 到 35 分鐘 |
| `python -m colliderlab ditau --skip-seeds` | 同上，但不做換 seed 再訓練 | 約 10 到 13 分鐘 |
| `python -m colliderlab ditau --experiments E0 E3` | 只跑指定的實驗 | 這兩個約 1 分鐘 |
| `python -m colliderlab jets` | 讀 repo 裡訓練好的 cache，評估 9 個分類模型（表上的 M0 到 M6，加上訓練比較久的 M0L、M1L）和兩個不用網路的對照，存 5 張圖和 `results/task3_results.json` | 約 1 分鐘 |
| `python -m colliderlab jets --models M0 M6` | 只評估指定的模型（代號見 4.3 節） | 約 45 秒 |
| `python -m colliderlab jets --retrain` | 不讀 cache，全部從頭訓練 | 約 50 分鐘 |
| `python -m colliderlab app` | 開互動介面，瀏覽器自動開 `http://localhost:8501` | 約 2 秒 |

完整執行的輸出在 `results/`。只跑一部分的時候（用了 `--region`、`--experiments`、`--skip-seeds` 或 `--models`），輸出寫到 `results/partial/`，不會蓋掉完整的結果。

### 互動介面

`python -m colliderlab app` 之後，左邊選頁面：

- 總覽：三題的主要數字。
- Dimuon 質量譜：選一個區間看標準分析的 fit；或切到「自訂單峰擬合」，自己拉質量範圍、格數，選峰的形狀（Gaussian／Voigt／Crystal Ball）和背景階數，馬上看到 fit、pull 和參數表。
- H→ττ 質量回歸：勾選要比較的方法，看修正後的 $`M(\tau\tau)`$ 分佈和寬度；挑一個事件看每顆 τ 修正前後的動量。
- H→bb̄ jet 分類：挑一個 jet 看影像、粒子列表和每個模型給的分數；拖門檻看 $`\varepsilon_s`$、$`\varepsilon_q`$ 和 background rejection。

### 在自己的程式裡用

```python
from colliderlab.dimuon.data import load_dimuon
from colliderlab.dimuon.single_peak import fit_single_peak

data = load_dimuon()  # 10 萬對 μ 子，data.mass 是 invariant mass
fit = fit_single_peak(data.mass, lo=80, hi=102, nbins=44, shape="voigt")
print(fit.p["m"], "±", fit.e["m"], "GeV")  # 峰的位置和統計誤差
fit.plot("Z", {"peak": "Z", "bkg": "background"})  # 資料 + fit + pull，回傳 matplotlib Figure
```

這個套件不用另外安裝，直接從 repo 最上層 import，所以這段要在 repo 最上層執行（或把程式檔放在最上層）。這個例子讓 Γ 也當自由參數，背景（式 (9)）用二次多項式，印出 90.877 ± 0.046 GeV；4.1 節的標準分析把 Γ 固定為 PDG 的值、背景用一次多項式，結果是 90.817 ± 0.039 GeV。

三個示範 notebook 有更完整的例子，用 `jupyter lab notebooks` 打開。

### 測試

```bash
pytest            # 快的測試
pytest -m slow    # 用真實資料重跑整個分析，和解答 notebook 的結果逐個數字比，並把三個示範 notebook 從頭執行一次
```

快的測試約半分鐘。`pytest -m slow` 約 30 分鐘，大部分時間花在把 Task 2 的網路全部重新訓練一次（包括換 seed 的那些）。

---

## 4. 執行成果展示

### 4.1 dimuon：8 個粒子的質量

8 個峰都 fit 到了。事件少的 5 個峰和 PDG 一致，事件最多的 3 個峰（J/ψ、Υ(1S)、Z）卻都比 PDG 低好幾個 σ。下表是 `python -m colliderlab dimuon` 的結果：質量的誤差是 fit 的統計誤差，pull 是式 (13)。J/ψ 和 ψ(2S) 的解析度是 Crystal Ball 的核心和較寬的 Gaussian 合起來的 rms 寬度 $`\sigma\sqrt{(1 - f_2) + f_2 k_2^2}`$，不含尾巴。

| 粒子 | fit 的質量 [GeV] | PDG 的質量 [GeV] | pull | 解析度 σ [MeV] | 訊號事件數 |
|---|---|---|---|---|---|
| ω(782) | 0.7817 ± 0.0016 | 0.7827 | -0.6 | 8.7 | 242 ± 28 |
| φ(1020) | 1.0204 ± 0.0014 | 1.0195 | +0.7 | 11.4 | 291 ± 30 |
| J/ψ(1S) | 3.09330 ± 0.00045 | 3.09690 | -8.0 | 32.5 | 6926 ± 103 |
| ψ(2S) | 3.6851 ± 0.0034 | 3.6861 | -0.3 | 38.8 | 315 ± 26 |
| Υ(1S) | 9.4439 ± 0.0031 | 9.4604 | -5.4 | 82.2 | 1932 ± 86 |
| Υ(2S) | 10.0171 ± 0.0099 | 10.0234 | -0.6 | 87.2 | 554 ± 64 |
| Υ(3S) | 10.338 ± 0.012 | 10.3551 | -1.4 | 89.9 | 456 ± 60 |
| Z | 90.817 ± 0.039 | 91.1879 | -9.5 | 1269.3 | 4773 ± 89 |

fit 的品質（$`D/\mathrm{ndf}`$）：ω/φ 區 112.5/92、J/ψ 區 119.0/118、Υ 區 117.7/129、Z 區 41.2/39。

事件少的 5 個峰（ω、φ、ψ(2S)、Υ(2S)、Υ(3S)）和 PDG 差不到 1.5σ。J/ψ、Υ(1S)、Z 的 pull 只用了統計誤差：這三個峰事件多、統計誤差非常小，所以千分之一到千分之四的偏差就是好幾個 σ。Z 把 fit 範圍的系統誤差也算進去，是 90.817 ± 0.039（統計）± 0.050（fit 範圍）GeV，仍然比 PDG 低 0.371 GeV（0.4%），5.8σ，結論是不一致。

為什麼偏低我沒有進一步驗證。可能是 μ 子的動量整體量得偏低，也可能是 μ 子放出光子讓峰左邊多一條尾巴，而 Υ 和 Z 用的形狀是對稱的。不過 J/ψ 已經用了有尾巴的 Crystal Ball，仍然偏低，所以第二個原因至少解釋不了 J/ψ。

![每個峰的 fit 質量相對 PDG 的差](results/task1_mass_offsets.png)

J/ψ 的峰形狀花了比較多功夫。一開始只用一個 Crystal Ball，$`D/\mathrm{ndf}`$ 是 183/120；加上較寬的 Gaussian（式 (8)）之後降到 119/118。fit 時 $`\alpha`$ 限制在 0.3 到 5、$`n`$ 在 1.05 到 60 之間，而 J/ψ 的 $`n`$ fit 出來停在下限 1.05。為了確認這不影響峰位，把 $`n`$ 分別固定在 1.5、2、3、5、10 各重做一次，J/ψ 的峰位最多只動 0.09 MeV（`charmonium_tail_check`），所以峰位幾乎不受尾巴形狀影響。

![J/ψ 和 ψ(2S) 區間的 fit](results/task1_fit_charmonium.png)

J/ψ 和 ψ(2S) 的 fit。圖下方的子圖是每一格的 pull $`(n_i - \mu_i)/\sqrt{\mu_i}`$，沒有成片偏一邊，表示形狀合理。

4.1 節開頭那張表的數字取自 `results/task1_results.json`。執行 `python -m colliderlab dimuon` 時終端機印出的是同一批結果（位數較少，另外多一欄 PDG 的分支比 BR(μμ)）；2026-12-11 實際執行的輸出節錄如下：

```text
particle          PDG mass [GeV]                  BR(μμ)       fitted peak [GeV]  σ_res [MeV]    N in range   pull
ω(782)          0.78266 ± 0.00013     (7.4 ± 1.8) × 10^-5         0.7817 ± 0.0016          8.7      242 ± 28     -0.6
φ(1020)         1.01946 ± 0.00002   (2.86 ± 0.22) × 10^-4         1.0204 ± 0.0014         11.4      291 ± 30      0.7
J/ψ(1S)         3.09690 ± 0.00001       (5.961 ± 0.033) %         3.0933 ± 0.0004         32.5     6926 ± 103    -8.0
ψ(2S)           3.68610 ± 0.00001       (0.799 ± 0.060) %         3.6851 ± 0.0034         38.8      315 ± 26     -0.3
Υ(1S)           9.46040 ± 0.00010       (2.480 ± 0.043) %         9.4439 ± 0.0031         82.2     1932 ± 86     -5.4
Υ(2S)          10.02340 ± 0.00050         (1.93 ± 0.17) %        10.0171 ± 0.0099         87.2      554 ± 64     -0.6
Υ(3S)          10.35510 ± 0.00050         (2.18 ± 0.21) %        10.3381 ± 0.0123         89.9      456 ± 60     -1.4
Z boson        91.18787 ± 0.00197     (3.3662 ± 0.0066) %        90.8165 ± 0.0390       1269.3     4773 ± 89     -9.5

Z: fit 90.817 ± 0.039 (stat) ± 0.050 (fit range) GeV  vs  PDG 91.1879 GeV, diff -0.371 GeV = -5.8 sigma (stat+syst)
```

### 4.2 ditau：修正後的 Higgs 質量

修正之後，$`M(\tau\tau)`$ 的 rms 從 21.2 GeV 降到 E6 的 4.5 GeV（bootstrap 95% 區間 4.2 到 4.7），平均從 78 GeV 回到 124 GeV。不過這個樣本的真值全都在 125 GeV 附近，網路有可能只是學到「答案是 125」，所以這些數字要配合本節後面的檢查一起看。

下表是 `python -m colliderlab ditau` 的結果（test set，24,031 個事件；真值都是 125 GeV）。$`M_\mathrm{vis}`$（visible mass）是不做任何修正、直接用兩顆 REC τ 的動量依式 (2) 算的質量；E2 的「τ 的可見質量」則是每一顆 τ 自己量到的質量。

| 方法 | 平均 [GeV] | rms [GeV] | σ68 [GeV] | 網路參數個數 |
|---|---|---|---|---|
| REC（不修正） | 77.6 | 21.2 | 18.4 | — |
| 固定縮放（每顆 τ 的動量乘一個固定常數，約 1.64） | 127.4 | 34.7 | 30.2 | — |
| E0：老師 notebook 原本的網路（6 → 64 → 2） | 131.7 | 15.9 | 10.9 | 578 |
| E1：加上標準化、選 validation 最好的 epoch | 129.6 | 19.2 | 10.8 | 578 |
| E2：再加 τ 的可見質量當輸入 | 130.2 | 17.2 | 11.0 | 706 |
| E3：改用繞 beam 軸轉動不變的輸入（$`p_T`$、$`\eta`$、$`\Delta\phi`$、$`M_\mathrm{vis}`$…） | 128.8 | 10.4 | 2.5 | 1,026 |
| E4：較深的網路（3 × 128），同時改用 SiLU、dropout、AdamW、cosine 學習率、early stopping | 128.8 | 10.9 | 2.2 | 35,074 |
| E5：目標改成 log，式 (15) | 125.6 | 6.9 | 0.6 | 35,074 |
| E6：目標包含方向，式 (16)(17) | 123.6 | 4.5 | 1.6 | 35,590 |

![修正前後的 M(ττ) 分佈](results/task2_mass_comparison.png)

![各方法的 rms 和 σ68，含 bootstrap 區間](results/task2_rms_bars.png)

只乘固定的常數（固定縮放）可以把平均拉回來，但寬度也跟著被乘大（rms 21.2 → 34.7 GeV，rms 除以平均都是 0.27），解析度沒有變好，所以需要逐事件的修正。

#### 換 random seed 再訓練

上表每個網路都只訓練一次（seed 2026）。為了看訓練的隨機性有多大，E0 另外換 8 個 seed（0 到 7）各訓練一次，E1 到 E6 各用 seed 0、1 再訓練一次。下表是 test set 的寬度，單位 GeV：

| 實驗 | 表上那次的 rms | 表上那次的 σ68 | 其他 seed 的 rms | 其他 seed 的 σ68 |
|---|---|---|---|---|
| E0 | 15.9 | 10.9 | 18.1 到 20.9（8 次） | 11.1 到 13.1 |
| E1 | 19.2 | 10.8 | 19.5、17.0 | 11.0、10.8 |
| E2 | 17.2 | 11.0 | 15.5、17.1 | 10.6、11.0 |
| E3 | 10.4 | 2.52 | 11.3、11.3 | 2.63、2.46 |
| E4 | 10.9 | 2.19 | 10.7、10.5 | 2.21、2.27 |
| E5 | 6.9 | 0.62 | 6.6、6.8 | 0.78、0.59 |
| E6 | 4.5 | 1.60 | 4.0、3.8 | 1.51、1.33 |

E0 另外 8 個 seed 的 rms 在 18.1 到 20.9 GeV，表上那次的 15.9 比這 8 次都低。E1（19.2、19.5、17.0）和 E2（17.2、15.5、17.1）落在 15 到 20 GeV，和 E0 的範圍重疊，看不出它們和 E0 有差別；表上 E0 → E1 → E2 的 rms 先升後降，不能當成退步或進步。

真正的變化從 E3 開始。E3 三次是 10.4 到 11.3，比 E2 最小的 15.5 還低 4 GeV 以上，σ68 也從約 11 降到約 2.5，這一步比 seed 造成的變動大很多。E4 三次 10.5 到 10.9，和 E3 重疊，看不出 E4 比 E3 窄。

E5 是 6.6 到 6.9，E6 是 3.8 到 4.5，範圍都不重疊。σ68 在 E5 是 0.59 到 0.78、在 E6 是 1.33 到 1.60，E6 比 E5 大這件事每個 seed 都一樣。E1 到 E6 每個只有三次，這些範圍只是粗略的估計。

#### 網路是不是只學到「質量是 125」

這個樣本的 $`M(\tau\tau)`$ 真值幾乎全是 125 GeV（約 16 萬個事件裡只有 6 個差超過 1 GeV，都不在 test set）。這代表網路不一定是在修動量，也可能只是把每個事件往 125 推。下面三個結果支持這個猜測：

1. 就算網路把每顆 τ 的修正量猜得完全正確，rms 還有 12.0 GeV（只修大小）和 8.3 GeV（E6 的目標）（`perfect_regression`）。這是因為約 2% 的事件有一顆 τ 的 REC 方向和 GEN 差很多：只修大小時方向還是 REC 的，E6 的目標又有 2.3 節說的限制範圍，這些事件都修不完全，把 rms 拉大。E5、E6 的 rms 比這個還小，表示網路不只在修動量，也學到「質量應該是 125」。
2. 完全不用網路，每個事件的動量直接乘 $`125/M_\mathrm{vis}`$，rms 就只剩 0.11 GeV（`no_network_prior`）。在這個樣本上，只要知道答案是 125，就比任何網路都準，所以網路有很強的動機去學這件事。
3. 換輸入（`input_test`）：E2 的輸入只多加一個 $`\ln M_\mathrm{vis}`$，σ68 就從 11.0 掉到 2.4 到 2.8 GeV，和 E3（2.5 GeV）一樣；反過來，E3 的輸入拿掉 $`\ln M_\mathrm{vis}`$，σ68 是 4.2 到 4.4 GeV。所以關鍵是 $`M_\mathrm{vis}`$ 這個輸入：有它就到 2.5 GeV 左右，其他輸入是原始動量還是繞 beam 軸轉動不變的量差別不大；沒有它的時候，轉動不變的輸入仍然比原始動量好。

所以這些數字說的是「在質量固定的樣本上能做到多窄」。沒有其他質量的樣本，沒辦法知道用在別的質量（例如 Z → ττ）會怎樣。

#### E6 有沒有修正方向

E6 的目標包含方向（圖和介面上 E6 叫「3-direction correction」，指的是訓練目標有式 (16) 的三個分量），但網路幾乎沒有改 τ 的方向。兩個向量的夾角用 $`\angle(\vec a, \vec b) = \arccos\left(\vec a\cdot\vec b / |\vec a||\vec b|\right)`$ 算：test set 上，修正前後每顆 τ 轉動角度的中位數是 0.5 mrad，而 REC 和 GEN 夾角的中位數是 9.7 mrad；修正後比 REC 更接近 GEN 方向的 τ 只有 49.0%。把方向改回 REC、只留 E6 修過的大小，rms 是 4.48 GeV，和 E6 本身一樣（`direction_report`，結果檔的 `e6_direction`）。

所以 E6 比 E5 窄，不是因為修了方向，而是大小的目標不同：$`t_0`$ 用的是 GEN 動量在 REC 方向上的投影，不是 $`|\vec p^{\,\mathrm{gen}}|`$，完美回歸的 rms 也因此從 12.0 降到 8.3 GeV（上面第 1 點）。

### 4.3 jets：分類器的比較

AUC 從老師原本 CNN 的 0.889 提高到 PFN 的 0.959。下面是 `python -m colliderlab jets` 的結果（80,000 個 jet，兩類各一半；train／validation／test = 56,000／12,000／12,000；數字是 test set 的）。前兩列是 2.4 節那兩個不用網路的對照。

| 模型 | 輸入 | test AUC（± 95% 區間的一半） | 準確率 | 參數個數 |
|---|---|---|---|---|
| 只用 jet mass（離峰多遠） | 一個數 | 0.855 ± 0.008 | — | — |
| 只用輕子 | 輕子個數和最硬輕子的 $`p_T`$ 比例，合成一個分數 | 0.758 ± 0.007 | — | — |
| M0：老師 notebook 原本的 CNN，14k 個 jet | 1-channel 影像 | 0.889 ± 0.006 | 82.2% | 524,802 |
| M1：同一個 CNN，全部訓練資料 | 1-channel 影像 | 0.898 ± 0.006 | 82.8% | 524,802 |
| M2：較深的 CNN 加翻轉增強 | 1-channel 影像 | 0.917 ± 0.005 | 85.1% | 191,858 |
| M3：同 M2 | 5-channel 影像 | 0.945 ± 0.004 | 87.8% | 192,434 |
| M4：同 M3，再加 11 個整體特徵 | 5-channel 影像＋特徵 | 0.955 ± 0.003 | 89.3% | 193,842 |
| M5：MLP | 最硬的 10 個粒子 | 0.833 ± 0.007 | 74.2% | 28,418 |
| M6：Particle Flow Network | 最多 96 個粒子＋特徵 | 0.959 ± 0.003 | 90.0% | 69,506 |

![ROC 曲線和 background rejection](results/task3_roc.png)

左邊是 ROC 曲線，右邊是 background rejection。在 signal efficiency 50% 的地方，background rejection 是 M0 約 26、M4 約 190、M6 約 320（test set 的 6,000 個輕夸克 jet 裡，分別有 227、32、19 個被判成 signal；後兩個個數少，統計誤差大）。

進步最大的一步是把影像分成 5 個 channel（M2 → M3，+0.028）。一個可能的原因是輕子：b quark 的 jet 比較常有輕子，training set 的 H → bb̄ jet 有 65% 帶輕子，輕夸克 jet 只有 17%，而且只看輕子就有 0.758 的 AUC（表的第二列）。我沒有單獨拿掉輕子的 channel 來驗證。

![兩類 jet 的平均影像](results/task3_average_images.png)

training set 裡兩類 jet 的平均影像：上列是 H → bb̄，下列是輕夸克；最左欄是全部粒子，右邊四欄是帶電強子、光子、中性強子、輕子各自的影像。H → bb̄ 的 jet 比較散，輕夸克的集中在中心；輕子那一欄 H → bb̄ 明顯比較亮。

M6 用的參數只有 M0 的 13%，AUC 卻是表上最高的。不過 M4 和 M6 的差（0.004）和誤差差不多大，不能說 M6 真的比 M4 好。

jet mass 這個對照，最早的寫法是直接拿質量當分數（越大越像 signal），test AUC 只有 0.704，ROC 曲線有一段掉到對角線下面。原因是 H → bb̄ 的 jet mass 是一個峰，輕夸克的 jet 在峰的兩邊都有，「越大越像」會把峰右邊的輕夸克 jet 也判成 signal。改成離峰多遠（2.4 節）之後是 0.855（validation 0.857），比只用輕子的 0.758 高，也比只看 10 個最硬粒子的 M5（0.833）高，但比老師原本的 CNN（0.889）低。

訓練更久不一定比較好。M0 的設定改成訓練 100 個 epoch、取最後一個 epoch（M0L），test AUC 掉到 0.861；M1 的 epoch 上限從 40 提高到 150（M1L），early stopping 在第 55 個 epoch 停下，AUC 還是 0.898。這兩個不放進上表，訓練曲線在 `results/task3_longer_training.png`。Task 3 的模型沒有換 seed 重訓。

### 4.4 互動介面

![互動介面的總覽頁](docs/images/app_overview.png)

總覽頁列出三個分析各一組主要的數字，都是直接讀 `results/` 裡的 JSON 結果檔。

![互動介面的 Dimuon 質量譜頁](docs/images/app_dimuon.png)

Dimuon 頁可以自己選區間和峰的形狀，馬上看到 fit 和 pull。

![互動介面的 H→ττ 質量回歸頁](docs/images/app_ditau.png)

H→ττ 頁可以勾選要比較的方法，看修正後的 $`M(\tau\tau)`$ 分佈和寬度；下面挑一個事件，看每顆 τ 在 REC、修正後和 GEN 的動量。圖中是 test set 編號 12345 的事件（從 0 算起），E6 把 $`M(\tau\tau)`$ 從 63.0 修正到 124.6 GeV（GEN 是 125.0 GeV）。

![互動介面的 jet 分類頁](docs/images/app_jets.png)

jet 分類頁可以挑一個 jet，看它的影像、粒子列表和每個模型給的分數。

### 4.5 怎麼確認結果是對的

最直接的檢查是和原本的作業比。三個指令寫出的結果檔，都和解答 notebook 的結果（存在 `tests/reference/`）逐個數字比過，完全相同；Task 2 的網路每次從頭訓練，只有訓練花的秒數每次不同。`pytest -m slow` 會重做這些比對（容許 1e-9 的相對誤差）。Task 3 平常讀 repo 裡的 cache，所以另外把 9 個分類模型全部從頭重訓過一次，每個 jet 的分數都和原本逐位元相同。

快的測試檢查公式本身，例如：

- invariant mass 在沿 beam 方向的 Lorentz boost 後不變；
- 每個 lineshape 的積分等於 $`N`$；
- 對已知參數產生的 toy 資料做 fit，能在誤差內還原參數；
- `decode` 是 `targets` 的反運算（式 (16) 的目標只對沒有碰到限制範圍的事件成立，限制範圍見 2.3 節）；
- jet 影像改用 `np.bincount` 的快速寫法，和老師原本用 `np.histogram2d` 的版本最多只差 $`3\times10^{-8}`$。

物理上的對照是 4.1 節和 PDG 的比較，以及 4.3 節兩個不用網路的分數。

全新下載測試做過兩次：在乾淨的資料夾建新的虛擬環境，照第 3 節安裝，再跑指令和測試。2026-11-21 那次跑了每個指令和全部測試，結果和 `tests/reference/` 相同，測試全部通過。11-28 更新之後又做了一次簡化的（完整的 ditau 和慢的測試沒有在新環境重跑），結果也相同。2026-12-11 最後一次修改程式之後，在開發環境把 195 個測試全部重跑了一次，都通過。細節在 [DEVELOPMENT.md](DEVELOPMENT.md) 第 6 節。

---

## 5. 程式架構說明

```
colliderlab/                 repo 最上層
├─ colliderlab/              套件本體
│  ├─ kinematics.py          four-momentum 的公式（三題共用）
│  ├─ paths.py               資料檔、結果檔的位置和讀寫
│  ├─ style.py               圖的共同樣式
│  ├─ cli.py                 python -m colliderlab <子命令>
│  ├─ dimuon/                質量譜和共振峰的 fit
│  ├─ ditau/                 H → ττ 質量回歸
│  ├─ jets/                  H → bb̄ jet 分類
│  └─ app/                   Streamlit 互動介面
├─ data/                     四個 ROOT 資料檔
├─ results/                  程式產生的圖、數字（JSON）、訓練好的網路（cache）
├─ notebooks/                三個示範 notebook；original/ 是老師給的原始 notebook（未修改）
├─ tests/                    pytest；reference/ 是解答 notebook 的輸出，驗收用
└─ docs/                     images/ 是介面截圖；dev/ 是開發時的模組對照表
```

三個子套件大致都是同一條路：讀資料 → 算物理量或建模型 → 畫圖；`pipeline.py` 把這些步驟串成完整分析，`cli.py` 再把它接到命令列。互動介面和示範 notebook 呼叫的是同一批函數，沒有另外寫一份計算。

共用的部分很少。`kinematics.py` 是式 (1) 到 (4)（能量、invariant mass、$`p_T`$、$`\phi`$、$`\eta`$、$`\Delta R`$），三題都用；最上層的 `cli.py` 把 `python -m colliderlab <子命令>` 交給各子套件的 `cli.py`；`paths.py` 管資料檔和結果檔的位置，部分執行時把輸出導到 `results/partial/` 也是它處理。

`dimuon/` 的資料從 `data.py` 的 `load_dimuon` 進來：讀 ROOT 檔、檢查每對電荷相反、算每一對的質量。峰和背景的形狀在 `lineshapes.py`，其中 `gaussian`、`voigt`、`crystal_ball` 回傳的值已經乘上事件數 $`N`$。fit 本身是 `binned_fit.py` 的 `BinnedFit`：`deviance` 算式 (11)（空的格子照 2.2 節的極限處理），`run` 呼叫 MIGRAD 和 HESSE，`signal_in_range` 做式 (12)。`resonances.py` 定義四個質量區間各自的模型（哪些峰、用哪個形狀、哪些參數共用或固定），4.1 節的檢查也在這裡：`charmonium_tail_check`（尾巴指數）、`charmonium_single_cb`（只用一個 Crystal Ball）、`z_range_variants`（換 fit 範圍）。`summary.py` 算 pull 和 Z 的系統誤差；`single_peak.py` 是互動介面用的通用單峰 fit，起始值自動決定。

`ditau/` 的 `data.py` 讀資料後切成 70/15/15：GEN 動量相同的事件分在同一組再切，避免同一個事件同時出現在 train 和 test。`features.py` 做三種網路輸入，`targets` 算式 (15)(16) 的目標（含 2.3 節說的限制範圍），`decode` 把網路輸出照式 (17) 還原成動量。`model.py` 是 MLP，`train.py` 是訓練迴圈（式 (14) 的 MSE、early stopping），`experiments.py` 的 `EXPERIMENTS` 列出 E0 到 E6 的設定。`metrics.py` 算式 (18)。4.2 節的分析都在 `analysis.py`：bootstrap、三個檢查，還有換 seed 再訓練。`seed_test` 用 `rerun` 以同樣的設定、不同的 seed 各訓練一次，只記下 test set 的平均、rms、σ68，不存網路。`pipeline.py` 的 `run_task2` 依序跑完，命令列加 `--skip-seeds` 就跳過換 seed 那段。

`jets/` 的 `data.py` 讀兩個 ROOT 檔，算每個粒子的 $`\Delta\eta`$、$`\Delta\phi`$（摺回 $`[-\pi, \pi)`$）、$`z`$ 和每個 jet 的動量、質量；`split_jets` 是固定的 70/15/15 切分。`images.py` 做式 (20) 的影像，`physics.py` 算 11 個整體特徵和只用輕子的分數（`lepton_score`），`particles.py` 準備 PFN 和 MLP 用的粒子列表。四種網路在 `models.py`。`registry.py` 記每個模型用哪個網路、哪種輸入、怎麼訓練：`MAIN_SPECS` 是表上的 M0 到 M6，`LONG_SPECS` 是訓練比較久的 M0L、M1L。`train.py` 用式 (22) 的 cross-entropy 訓練，結果存成 cache；`evaluate.py` 算式 (23)(24)。jet mass 的對照分數在 `pipeline.py` 的 `run_baselines`。`explore.py` 是給互動介面用的：單一 jet 的影像和分數、某個門檻下的 $`\varepsilon_s`$、$`\varepsilon_q`$、$`1/\varepsilon_q`$。

`app/` 的 `main.py` 和 `pages/` 是四個頁面，只放畫面；頁面用到的計算和畫圖都在 `helpers.py`，它呼叫上面三個子套件的函數，可以不開瀏覽器單獨測試。`cache.py` 讓讀資料、讀模型這些慢的步驟只做一次。

### 主要函數和式子的對應

「式」是第 2 節的編號。

| 式 | 模組 | 主要函數 |
|---|---|---|
| (1)(2) | `kinematics.py` | `energy`、`invariant_mass` |
| (3)(4) | `kinematics.py` | `transverse_momentum`、`azimuth`、`pseudorapidity`、`wrap_angle`、`delta_r` |
| (5) 到 (9) | `dimuon/lineshapes.py` | `gaussian`、`voigt`、`crystal_ball`、`cb_plus_gauss`、`exp_poly` |
| (10)(11) | `dimuon/binned_fit.py` | `BinnedFit.deviance`、`BinnedFit.run` |
| (12) | `dimuon/binned_fit.py` | `BinnedFit.signal_in_range` |
| (13)、Z 的系統誤差 | `dimuon/summary.py` | `peak_rows`、`z_range_syst`、`z_total_error` |
| (14) | `ditau/train.py` | `train` |
| (15)(16) | `ditau/features.py` | `local_frame`、`targets` |
| (17) | `ditau/features.py` | `decode` |
| (18)、bootstrap | `ditau/metrics.py`、`ditau/analysis.py` | `summarize`、`sigma68`、`bootstrap_widths` |
| (19) | `jets/data.py` | `build_jet_data` |
| (20) | `jets/images.py` | `PixelMap`、`build_images` |
| (21) | `jets/models.py` | `PFN` |
| (22) | `jets/train.py` | `train_once` |
| (23)(24) | `jets/evaluate.py` | `roc_points`、`auc_score`、`auc_error95` |

---

## 6. 參考資料來源

1. 陳凱風老師給的三個練習作業 notebook：`Task1_dimuon_mass`、`Task2_Htautau_regression`、`Task3_Hbb_jet_tagging`。原檔未修改，放在 `notebooks/original/`；四個 ROOT 資料檔也是老師提供的。Task 2 是模擬資料（老師的 notebook 有寫）；Task 3 分成 H → bb̄ 和輕夸克兩個檔，事先就知道每個 jet 的來源，所以也是模擬。Task 1 是 CMS 實驗公開的真實對撞資料（CMS Open Data，<https://opendata.cern.ch>），檔案是老師為這個練習準備的。我用了哪些、改了哪些，寫在 [DEVELOPMENT.md](DEVELOPMENT.md)。
2. F. Takahashi et al. (Particle Data Group), "Review of Particle Physics," *Int. J. Mod. Phys. A* **41** (2026) 2630011，<https://pdg.lbl.gov>。質量、寬度和分支比用官方的 `pdg` Python 套件 2026.0 版讀取（<https://github.com/particledatagroup/api>），套件標示的出處就是這一版 Review。4.1 節比較用的質量、Voigt 固定的 $`\Gamma`$ 都從這裡來。
3. F. James and M. Roos, "Minuit: a system for function minimization and analysis of the parameter errors and correlations," *Comput. Phys. Commun.* **10** (1975) 343。2.2 節的 MIGRAD、HESSE 出自這套程式；iminuit 是它的 Python 介面。
4. Crystal Ball function：M. Oreglia, Ph.D. thesis, SLAC-R-236 (1980)；J. Gaiser, Ph.D. thesis, SLAC-R-255 (1982)；T. Skwarnicki, Ph.D. thesis, DESY F31-86-02 (1986)。式 (7) 的形狀出自這三篇。
5. L. de Oliveira, M. Kagan, L. Mackey, B. Nachman, A. Schwartzman, "Jet-images — deep learning edition," *JHEP* **07** (2016) 069, arXiv:1511.05190。2.4 節把 jet 畫成影像交給 CNN 的做法。
6. P. T. Komiske, E. M. Metodiev, J. Thaler, "Energy Flow Networks: Deep Sets for Particle Jets," *JHEP* **01** (2019) 121, arXiv:1810.05165。Particle Flow Network（式 (21)）的出處。
7. B. Efron, "Bootstrap methods: another look at the jackknife," *Ann. Statist.* **7** (1979) 1。4.2、4.3 節的誤差都用 bootstrap 估計。
8. S. Baker and R. D. Cousins, "Clarification of the use of chi-square and likelihood functions in fits to histograms," *Nucl. Instrum. Meth.* **221** (1984) 437。式 (11) 的 Poisson deviance。
9. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," arXiv:1412.6980；I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," arXiv:1711.05101（AdamW）；I. Loshchilov and F. Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts," arXiv:1608.03983（cosine 學習率）。2.3、2.4 節的網路用這些方法訓練。
10. S. Ioffe and C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift," arXiv:1502.03167（M2 到 M4 的 CNN）；G. E. Hinton et al., "Improving neural networks by preventing co-adaptation of feature detectors," arXiv:1207.0580（dropout）；S. Elfwing, E. Uchibe, K. Doya, "Sigmoid-weighted linear units for neural network function approximation in reinforcement learning," *Neural Networks* **107** (2018) 3（SiLU）。

用到的套件（版本是開發時實際安裝的，和 `requirements-lock.txt` 相同）：

11. NumPy 2.5.3 <https://numpy.org>、SciPy 1.18.1 <https://scipy.org>（`voigt_profile`、`crystalball`）、Matplotlib 3.11.2 <https://matplotlib.org>
12. uproot 5.7.7 <https://github.com/scikit-hep/uproot5>（讀 ROOT 檔）、awkward 2.14.0 <https://github.com/scikit-hep/awkward>（uproot 需要）、iminuit 2.33.0 <https://github.com/scikit-hep/iminuit>（MINUIT 的 Python 介面）、pdg 2026.0 <https://pypi.org/project/pdg/>
13. PyTorch 2.14.1 <https://pytorch.org>、scikit-learn 1.9.1 <https://scikit-learn.org>（`roc_curve`、`roc_auc_score`）
14. Streamlit 1.67.0 <https://streamlit.io>（互動介面）、pytest 9.2.0 <https://pytest.org>（測試）、JupyterLab 4.6.4 <https://jupyter.org>（示範 notebook）

AI 工具：

15. Claude（Anthropic）和 Gemini（Google）。用在哪裡、怎麼驗證，寫在 [AI_USAGE.md](AI_USAGE.md)。
