# NASA TN D-888 飛行實測資料（數位化）

**來源**：Charles B. Rumsey and Dorothy B. Lee, *Measurements of Aerodynamic Heat Transfer and Boundary-Layer Transition on a 15° Cone in Free Flight at Supersonic Mach Numbers up to 5.2*, NASA Technical Note D-888, Langley Research Center, August 1961（NACA Langley 1956 年完成）。
NTRS：<https://ntrs.nasa.gov/citations/19980235513>。美國政府著作，屬公有領域。

## 試驗內容

- 三節火箭推進模型（M-5 JATO 兩節助推 + T-40 主發動機），1956 年於 Wallops Island 以 70° 仰角發射。
- 鼻錐：15° 全角（半角 7.5°）尖錐，長 31 in；旋壓 Inconel 蒙皮，厚約 0.027 in，外表面拋光。
- 熱電偶點焊在蒙皮**內表面**，距尖端 6.5、9.5、11、12.5、14、15.5、17、25、29 in，每 0.2 s 取樣。
- 遙測在 t ≈ 23.4 s（Mach 5.2）失效，溫度資料到此為止。
- 報告由量測的熱傳係數判定：6.5、9.5、11 in 在 15–23.4 s 全程為層流；25、29 in 為紊流。
- 報告計算熱傳係數時取發射率 0.3，並忽略太陽輻射與蒙皮對內部遮罩的輻射。

## 檔案

| 檔案 | 內容 | 來源圖 |
|---|---|---|
| `trajectory.csv` | 時間、飛行 Mach 數、高度（ft、m），0.4–27.8 s，每 0.1 s | 圖 2（下）、圖 3 |
| `skin_temperature.csv` | 站 6.5 in 與 29 in 的蒙皮溫度（°F、°C），每 0.1 s | 圖 4(a) |

## 數位化方法與誤差

1. 以原始掃描解析度（約 300 dpi）將 PDF 頁面轉成影像。
2. 以主格線位置校正座標軸。
3. 用 3×3 侵蝕移除細格線，留下較粗的曲線，再逐欄追蹤曲線中心。
4. 以局部二次擬合剔除格線交點雜點，再重新取樣為每 0.1 s。
5. 把追蹤結果疊回原圖，以目視確認。

估計誤差：時間約 ±0.1 s，Mach 數約 ±0.03，高度約 ±200 ft，溫度約 ±5 °F（±3 K）。

**沒有數位化的部分**：
- 站 29 in 在 t < 15.9 s、站 6.5 in 在 t < 9.6 s 這兩段沒有數位化。兩條曲線在這些時段幾乎重疊，無法可靠分開。
- 其他七個站（圖 4(b)）沒有數位化。

驗證案例 V19 從 t = 14.0 s 開始比對，初始溫度取站 6.5 in 的量測值 55.1 °C。依圖 4(a)，兩站在 14–15 s 的溫度相同。

## 在程式中使用

```python
from thermal_sim.flightdata import load_d888, simulate_d888
traj, skin = load_d888()
r = simulate_d888()          # 以量測彈道驅動模型，回傳比較統計
print(r.stats)
```
