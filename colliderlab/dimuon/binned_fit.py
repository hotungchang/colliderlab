"""Binned Poisson likelihood fit（用 iminuit 的 Minuit）。

做法：把質量分成 nbins 格，第 i 格有 n_i 個事件，模型預測第 i 格有 mu_i 個。
每一格的事件數是 Poisson 分布，所以要最小化 Poisson deviance

    D = 2 * sum_i [ mu_i - n_i + n_i * ln(n_i / mu_i) ]

D 和 -2 ln L 只差一個和參數無關的常數，所以 errordef = 1，HESSE 給的就是 1σ 統計誤差。
D/ndf 接近 1 表示 fit 得不錯（ndf = 格數 - 自由參數數）。
D 也叫 Poisson χ²（Baker–Cousins 的 likelihood χ²）：命令列印的 D/ndf，和圖標題、互動 app 上寫的
Poisson χ²/ndf 是同一個數（就是 minuit.fval）。

模型寫成一個 density 函數：density(x, P) 回傳 (總和, {成分名稱: 成分})，單位 events/GeV，
P 是 {參數名稱: 值}。第 i 格的 mu_i = density(格中心) * 格寬。

    BinnedFit.run              MIGRAD 找最小值，HESSE 算誤差和 covariance matrix
    BinnedFit.signal_in_range  訊號在 fit 範圍內的事件數和誤差
    BinnedFit.plot             資料 + fit + pull 圖
    background_start           背景的起始值（平的）
    use_dimuon_style           Task 1 的圖的字級（17），BinnedFit.plot 和 figures.py 畫圖前呼叫
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from iminuit import Minuit

from colliderlab.style import use_style


def use_dimuon_style() -> None:
    """Task 1 的圖字比較大（17）。style.py 是三個 Task 共用的，所以只在這裡改；
    Task 2、3 畫圖前會自己呼叫 use_style()，字級會回到 15。"""
    import matplotlib.pyplot as plt

    use_style()
    plt.rcParams["font.size"] = 17


# density(x, P) → (總和, {成分名稱: 成分})
Density = Callable[[np.ndarray, dict], tuple[np.ndarray, dict]]


def background_start(data, lo: float, hi: float, nbins: int, order: int) -> dict:
    """背景 exp_poly 的起始值：一條平的線，高度是平均每格的事件數，所以只有 b0 不是 0。"""
    n, _ = np.histogram(data, bins=nbins, range=(lo, hi))
    bin_width = (hi - lo) / nbins
    start = {"b0": np.log(max(n.mean(), 1) / bin_width)}  # density 的單位是 events/GeV，所以除以格寬
    for i in range(1, order + 1):
        start[f"b{i}"] = 0.0
    return start


class BinnedFit:
    """一個質量區間的 binned fit。建好之後呼叫 run()。

    屬性的名字很短，因為其他檔案常用到（例如 fit.p["m_z"]、fit.e["m_z"]）：

        n        每一格的事件數（長度 nbins 的 array）
        edges    格子的邊界（長度 nbins + 1）
        xc       每一格的中心 [GeV]
        w        格寬 [GeV]
        p        fit 出來的參數值 {名稱: 值}
        e        每個參數的 1σ 統計誤差 {名稱: 誤差}
        ndf      自由度 = 格數 − 自由參數數
        minuit   iminuit 的 Minuit 物件；minuit.fval 是最小的 D
    """

    def __init__(self, data, lo: float, hi: float, nbins: int, start: dict, density: Density,
                 limits: dict | None = None, fixed: tuple[str, ...] = ()):
        """start 是 {參數名稱: 起始值}，limits 是 {參數名稱: (下限, 上限)}（None 表示那一邊沒有限制），
        fixed 是 fit 時固定不動的參數名稱。"""
        self.lo = lo
        self.hi = hi
        self.density = density
        self.n, self.edges = np.histogram(data, bins=nbins, range=(lo, hi))
        self.xc = 0.5 * (self.edges[1:] + self.edges[:-1])  # 每格的中心
        self.w = self.edges[1] - self.edges[0]  # 格寬 [GeV]
        self.names = list(start)
        self.minuit = Minuit(self.deviance, np.array(list(start.values()), float), name=self.names)
        self.minuit.errordef = Minuit.LEAST_SQUARES  # 就是 1（D 和 chi^2 一樣用 1）
        for name, limit in (limits or {}).items():
            self.minuit.limits[name] = limit
        for name in fixed:
            self.minuit.fixed[name] = True

    def deviance(self, params) -> float:
        """Poisson deviance D。Minuit 傳進來的 params 是照 self.names 順序的一串數字。"""
        P = dict(zip(self.names, params))
        total, _ = self.density(self.xc, P)
        mu = np.clip(total * self.w, 1e-9, None)  # mu 不能是 0，不然 ln(n/mu) 算不出來
        n = self.n
        # n = 0 的格子 n*ln(n/mu) 應該是 0：把 ln 裡的 n 換成 1，乘上 n = 0 之後就是 0
        return 2.0 * np.sum(mu - n + n * np.log(np.where(n > 0, n, 1) / mu))

    def run(self, tolerate_limit: bool = False) -> "BinnedFit":
        """MIGRAD 找最小值，HESSE 算誤差；沒有收斂就丟出 RuntimeError。

        有參數停在限制上時（例如 Voigt 的自然寬度 = 0），MIGRAD 找得到最小值，
        但 HESSE 在邊界上算不出好的 covariance matrix。tolerate_limit = True 的話，
        就把停在限制上的參數固定住（ndf 會多 1），再對其他參數重算一次 HESSE。
        只有互動 app 的單峰 fit 用這個選項，各區間的 fit 都用預設的 False。
        """
        self.minuit.migrad()
        migrad_valid = self.minuit.valid
        self.minuit.hesse()
        if not self.minuit.valid and tolerate_limit and migrad_valid:
            for param in self.minuit.params:
                for limit in (param.lower_limit, param.upper_limit):
                    if limit is not None and abs(param.value - limit) < 1e-4:  # 停在（或貼著）限制上
                        self.minuit.fixed[param.name] = True
            self.minuit.hesse()
            fmin = self.minuit.fmin
            if fmin.has_accurate_covar and not fmin.hesse_failed:
                return self
        if not self.minuit.valid:
            raise RuntimeError("fit did not converge")
        return self

    @property
    def p(self) -> dict:
        """fit 出來的參數值 {名稱: 值}。"""
        return dict(zip(self.names, self.minuit.values))

    @property
    def e(self) -> dict:
        """每個參數的 1σ 統計誤差 {名稱: 誤差}（HESSE）。"""
        return dict(zip(self.names, self.minuit.errors))

    @property
    def ndf(self) -> int:
        """自由度 = 格數 − 自由參數數（固定的參數不算）。"""
        return len(self.n) - self.minuit.nfit

    def signal_in_range(self, key: str) -> tuple[float, float]:
        """成分 `key` 在 fit 範圍內的事件數 S（把 density 的那個成分從 lo 積到 hi），和它的誤差。

        參數 N 是對所有質量積分，包含範圍外的尾巴，所以不能直接當範圍內的訊號數。
        誤差傳遞：sigma_S = sqrt(g^T C g)，C 是 HESSE 的 covariance matrix，
        g_i = dS/dp_i 用中央差分算：g_i ≈ [S(p_i + h) − S(p_i − h)] / (2h)，
        步長 h 是參數大小的 1e-4 倍；參數接近 0 時至少 1e-7（= 1e-4 × 1e-3），免得 h 變成 0。
        """
        x = np.linspace(self.lo, self.hi, 20001)
        values = np.array(self.minuit.values)
        cov = np.array(self.minuit.covariance)

        def events(v):
            """參數是 v 的時候，成分 key 在範圍內的事件數（梯形法積分）。"""
            _, comps = self.density(x, dict(zip(self.names, v)))
            return np.trapezoid(comps[key], x)

        grad = np.zeros(len(values))
        for i in range(len(values)):
            step = np.zeros(len(values))
            step[i] = 1e-4 * max(abs(values[i]), 1e-3)
            grad[i] = (events(values + step) - events(values - step)) / (2 * step[i])
        return events(values), float(np.sqrt(grad @ cov @ grad))

    def plot(self, title: str, comp_labels: dict, legend_loc: str = "best", headroom: float | None = None,
             legend_cols: int = 1):
        """上圖是資料、總和和各成分，下圖是 pull = (n - mu)/sqrt(mu)。回傳 Figure（不存檔、不顯示）。

        comp_labels 是 {成分名稱: 圖例文字}；headroom 是 y 軸上限為資料最高點的幾倍（上面留空間放圖例）；
        legend_cols 是圖例分幾欄。
        """
        import matplotlib.pyplot as plt

        use_dimuon_style()
        x = np.linspace(self.lo, self.hi, 1500)
        total, comps = self.density(x, self.p)
        mu_bins = self.density(self.xc, self.p)[0] * self.w
        fig, (ax, axp) = plt.subplots(2, 1, figsize=(7.6, 6.2), sharex=True,
                                      gridspec_kw=dict(height_ratios=[3, 1], hspace=0.06))
        ax.errorbar(self.xc, self.n, yerr=np.sqrt(np.maximum(self.n, 1)), fmt="o", ms=3, color="k",
                    label="Data", zorder=3)
        ax.plot(x, total * self.w, color="C3", lw=2, label="Total fit")
        line_styles = ["--", "-.", ":"]
        for i, (key, label) in enumerate(comp_labels.items()):
            color = i
            if i >= 3:
                color = i + 1  # C3 是 Total fit 用的紅色，成分跳過它
            ax.plot(x, comps[key] * self.w, ls=line_styles[i % 3], lw=1.8, color=f"C{color}", label=label)
        if self.w < 0.1:
            ax.set_ylabel(f"Entries / {1000 * self.w:.0f} MeV")
        else:
            ax.set_ylabel(f"Entries / {self.w:.2g} GeV")
        ax.set_title(f"{title}   (Poisson χ²/ndf = {self.minuit.fval:.0f}/{self.ndf})", fontsize=16)
        ax.legend(fontsize=14, loc=legend_loc, ncol=legend_cols)
        ax.set_ylim(bottom=0)
        if headroom:
            ax.set_ylim(top=headroom * np.max(self.n + np.sqrt(self.n)))
        axp.errorbar(self.xc, (self.n - mu_bins) / np.sqrt(mu_bins), fmt="o", ms=2.5, color="k")
        axp.axhline(0, color="C3")
        axp.set_ylim(-4.5, 4.5)
        axp.set_ylabel("Pull")
        axp.set_xlabel("Dimuon invariant mass [GeV]")
        return fig
