"""colliderlab：用 Python 分析對撞機資料的小工具箱。

三個子套件各處理一個物理問題：

    colliderlab.dimuon   雙 μ 子 invariant mass 譜：擬合共振峰，和 PDG 的質量比較
    colliderlab.ditau    H → ττ：用 neural network 修正 τ 的動量，讓重建的 Higgs 質量更準
    colliderlab.jets     H → bb fat jet 和輕夸克 jet 的分類（CNN、Particle Flow Network）

共用的部分：

    colliderlab.kinematics   four-momentum 的公式（能量、invariant mass、pT、η、φ、ΔR）
    colliderlab.paths        資料檔和結果檔放在哪裡、怎麼讀寫
    colliderlab.style        圖的共同樣式
    colliderlab.cli          命令列入口：python -m colliderlab <子命令>
"""

__version__ = "0.1.0"
