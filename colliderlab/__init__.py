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

程式的註解裡提到三種 notebook：

    老師的 notebook   notebooks/original/：老師給的三個練習作業，原檔沒有改過
    解答 notebook     作業階段寫的 Task1/2/3_solution，沒有放進 repo；它們的輸出存在 tests/reference/，
                      套件算出的結果拿來和這些輸出比對
    示範 notebook     notebooks/01–03：一步一步呼叫這個套件的函數
"""

__version__ = "0.1.0"
