# Cube Thermal：立方衛星／火箭 熱平衡模擬器

**結果展示頁**：<https://timmytsaa.github.io/cube-thermal/>　·　**驗證報告**：<https://timmytsaa.github.io/cube-thermal/validation/>　·　授權：MIT

以 Python 撰寫的熱分析軟體，包含：

- **立方衛星在軌熱模型**：1U–12U、多節點（6 面板＋內部元件）、太陽／反照／地球紅外熱環境、地影、姿態（對地、對日、慣性、翻滾）、內部灰體輻射、溫控加熱器。
- **火箭上升段氣動熱模型**：2-DOF 彈道、美國標準大氣 1976、駐點（Fay–Riddell）與表面（Eckert 參考溫度＋Taylor–Maccoll 圓錐流場）加熱、多層壁面 1-D 傳導、酬載艙。
- **圖形化介面**（繁體中文，Tkinter）與可直接放進簡報的圖表（PNG/PDF/SVG、3D 機體溫度、GIF 動畫）。
- **驗證套件**：21 個驗證案例，對照精確解析解、官方標準表列值、文獻型錄值、獨立數值方法，以及兩組公開實測資料（NASA 火箭自由飛行蒙皮溫度、MinXSS-1 立方衛星在軌溫度）；可一鍵產生 HTML 驗證報告。
- **試驗資料比對與校準**：匯入熱真空（熱平衡）試驗或在軌遙測 CSV，計算 ΔT 統計並依準則判定，再自動校準不確定參數。

## 安裝

需要 Python 3.10 以上。

```powershell
git clone https://github.com/timmytsaa/cube-thermal.git
```

```powershell
cd cube-thermal
```

```powershell
pip install -r requirements.txt
```

只依賴 `numpy`、`matplotlib`（`pillow` 用於 GIF 動畫）。不需要 SciPy。

## 快速開始

圖形介面（或直接雙擊 `啟動GUI.bat`）：

```powershell
python run_gui.py
```

命令列：

```powershell
python -m thermal_sim cubesat --config examples/cubesat_3U_nadir_nominal.json --out results/cubesat --gif
```

```powershell
python -m thermal_sim rocket --config examples/rocket_default.json --out results/rocket
```

```powershell
python -m thermal_sim validate --out validation_report
```

```powershell
python -m thermal_sim correlate --config examples/cubesat_3U_nadir_nominal.json --test my_tvac_test.csv --map map.json
```

重新產生結果展示頁（`docs/index.html`，GitHub Pages 使用此資料夾）：

```powershell
python -m thermal_sim showcase --out docs
```

單元測試（包含全部驗證案例）：

```powershell
python -m pytest -q
```

## 圖形介面

| 頁籤 | 內容 |
|---|---|
| 立方衛星 | 尺寸、面板材料、各面塗層與太陽電池覆蓋率、內部元件表（質量、比熱、功耗、安裝熱導、加熱器、容許溫度）、軌道高度、β 角、姿態、冷／標稱／熱工況。圖表：溫度歷時（灰底為地影）、各面熱通量、軌道 3D、機體 3D（時間滑桿＋GIF）、溫度範圍 vs 容許值、β 角年變化（含 J2 進動、太陽同步軌道）。 |
| 火箭 | 推進（平均推力或推力曲線 CSV）、發射仰角、導軌、加熱站位表（駐點／圓錐／圓柱、材料、厚度）、酬載。圖表：彈道、氣動加熱與恢復溫度、壁面／酬載溫度、壁厚方向溫度分布。 |
| 試驗資料比對／校準 | 載入 CSV、指定感測器對應節點、比對（平均 ΔT、σ、RMS、最大 ΔT）、Nelder–Mead 自動校準 G_edge、內部發射率、安裝熱導倍率、功耗倍率。 |
| 驗證 V&V | 執行全部 21 個案例、逐案檢視圖與指標、輸出 HTML 報告。 |

所有圖都能用「匯出圖檔」存成 PNG／PDF／SVG（200 dpi），溫度歷時可匯出 CSV。

## 驗證結果

`python -m thermal_sim validate` 會重跑以下案例並寫出 `validation_report/index.html`（圖片內嵌，可直接分享）、`figures/*.png`、`summary.json`。

| ID | 案例 | 對照的可信賴結果 | 類別 |
|---|---|---|---|
| V01 | 集總熱容冷卻、時間收斂階數 | 指數解析解；Euler 1 階、BDF2 2 階 | A 解析解 |
| V02 | 純輻射冷卻 | T(t) = (T0⁻³ + 3σεAt/C)^(−1/3) | A 解析解 |
| V03 | 輻射平衡溫度 | 向日平板、1 AU 黑體球 ≈ 278 K | A 解析解 |
| V04 | 雙節點網路 | 線性 ODE 特徵值解 | A 解析解 |
| V05 | 半無限固體定熱通量 | Carslaw & Jaeger erfc 解 | A 解析解 |
| V06 | 複合壁穩態 | 串聯熱阻 | A 解析解 |
| V07 | 時變邊界溫度 | 線性升溫解析解 | A 解析解 |
| V08 | 灰體封閉空間 | 同心球、無限平行板公式 | A 解析解 |
| V09 | 箱體內部視角因子 | Howell 型錄（立方體 0.1998／0.2000）＋蒙地卡羅射線追蹤 | B 文獻基準 |
| V10 | 平板對地球視角因子 | 閉合式 vs 球冠數值積分（300 km–GEO） | B 文獻基準 |
| V11 | 地影時間 | 解析式；ISS 最長地影約 36 min | B 文獻基準 |
| V12 | 標準大氣 | USSA-1976 官方表列值（13 個高度） | B 文獻基準 |
| V13 | 火箭彈道 | Tsiolkovsky 與定重力閉合解 | A 解析解 |
| V14 | 駐點加熱 | Sutton–Graves、Detra–Kemp–Riddell（震波管數據擬合） | C 交叉比對 |
| V15 | 圓錐流場 | Mach 角極限、高超音速相似律、楔形震波上界 | C 交叉比對 |
| V16 | 整機組裝 | 等溫黑體翻滾立方衛星手算能量平衡 | D 一致性 |
| V17 | 能量守恆 | 立方衛星與火箭完整暫態 ΣCΔT = ∫P dt | D 一致性 |
| V18 | 溫度相依比熱 | 集總節點 ∫C(T)dT = Qt 解析解、1 階收斂 | A 解析解 |
| V19 | 火箭飛行實測 | NASA TN D-888：15° 圓錐蒙皮溫度（Mach 1–5.2），以量測彈道驅動模型 | M 實測資料 |
| V20 | 立方衛星在軌實測 | MinXSS-1（3U、ISS 軌道、對日指向）冷／熱工況 5 個子系統溫度範圍，本程式未調參 | M 實測資料 |
| V21 | 校準後交叉驗證 | MinXSS-1：只用冷工況校準 3 個參數，熱工況作獨立檢驗 | M 實測資料 |
| E1 | 相關性方法示範 | 雙生試驗：從合成資料找回已知參數 | 方法示範 |

**V19 結果**：判定準則在比對前訂定（最大誤差 ≤ 25 K、RMS ≤ 15 K）。
- 層流位置（距尖端 6.5 in）通過：最大誤差 16.9 K、RMS 10.2 K。
- 紊流位置（29 in）未通過：最大誤差 36.7 K、RMS 15.9 K。誤差集中在 t ≈ 17.7 s 的急升段，量測升溫率約 140 K/s，模型的升溫約提前 0.27 s。t ≥ 19 s 之後誤差在 13 K 以內。

**V20 結果**：判定準則在比對前訂定，採論文的 10 °C 門檻：中點差 RMS ≤ 10 K，且至少 70% 在 10 K 內。
- 本程式依論文附錄參數建模、不調參，結果整體偏冷：RMS 19.8 K，3/10 在 10 K 內，未通過。
- 對照：論文以熱平衡試驗調參後的模型為 RMS 10.7 K、9/10 在 10 K 內。
- 差異來自模型簡化：每面只有一個節點（太陽能板與結構合併）、未建模展開式太陽能板、黑色陽極處理導軌與儀器開孔。
- 這說明沒有試驗數據時，簡化模型的絕對溫度可能差 15–20 K，設計時應以熱平衡試驗配合本程式的比對與校準功能修正參數。數值來自 Mason et al.（2018）圖 18，假設列在 `thermal_sim/minxss.py`。

**V21 結果**：只用冷工況（β≈1°）校準，熱工況（β≈75°）完全不參與、作獨立檢驗。
- 先做一項結構改進：機身太陽能板改為獨立節點（看到 V20 後加入）。
- 校準 3 個參數：黑色導軌面積比、面板間熱導、內部安裝熱導倍率，各有事先訂定的物理範圍。
- 熱工況的獨立預測達到 V20 的準則：中點差 RMS 8.4 K、4/5 在 10 K 內，通過。
- 但兩個參數停在範圍邊界，冷工況訓練誤差仍有 RMS 11 K，X123 電子盒仍偏冷約 15 K，表示模型還缺少部分熱路徑。

這項結果如實保留為「未通過」，測試中標記為預期失敗（xfail）。資料來源與數位化方法見 [data/nasa_tn_d888/README.md](data/nasa_tn_d888/README.md)。

**解讀**：A–D 類證明求解器與各物理模組的數學／數值實作正確，且與標準及文獻一致。M 類用公開的實測資料檢驗整體模型。你的立方衛星的材料光學性質、接觸熱導、元件功耗等**設計參數**是否正確，只能用你的硬體量測確認，請見下一節。

## 用實際試驗資料驗證

1. 在「立方衛星」頁設定與試驗相同的條件並執行。熱真空熱平衡試驗可把太陽／反照／紅外設為 0，以 `ThermalNetwork` API 加入腔壁（shroud）邊界節點與紅外燈負載；在軌遙測則直接使用軌道模式。
2. 準備 CSV：第一欄時間（秒、分、時或 `HH:MM:SS`），其餘每欄一個感測器（°C）。格式見 `examples/test_data_template.csv`。
3. 「試驗資料比對」頁載入 CSV，為每個感測器選擇對應節點，設定時間偏移與準則，按「比對」。
4. 預設準則 |平均 ΔT| ≤ 2 K、σ ≤ 3 K、單點 |ΔT| ≤ 5 K（歐洲熱控實務常用值，可依專案需求修改）。
5. 未通過時，勾選要校準的參數並執行「自動校準」，結果會回填到立方衛星頁。校準後的參數應合乎物理範圍，並用另一組試驗工況交叉檢查（避免過度擬合）。

「產生示範試驗檔」會產生雙生試驗的合成資料，只用來練習流程，不是真實量測。

**火箭飛行資料**：若有飛行電腦或追蹤雷達的時間–高度–速度（或 Mach）記錄，可用 `trajectory_from_table` 取代模擬彈道，直接驅動氣動加熱模型，再與蒙皮溫度量測比較（做法同 V19）：

```python
from thermal_sim.trajectory import trajectory_from_table
from thermal_sim.rocket import RocketThermalConfig, simulate_rocket
traj = trajectory_from_table(t, altitude_m, mach=mach)      # 或 V=speed_m_s
res = simulate_rocket(RocketThermalConfig(...), traj)
```

## Python API 範例

```python
from thermal_sim.cubesat import CubeSatConfig, simulate_cubesat
from thermal_sim import plotting as P

cfg = CubeSatConfig(size="3U", altitude_km=550, beta_deg=45, attitude="nadir", env_case="hot")
res = simulate_cubesat(cfg)
print(res.summary_table())
P.fig_cubesat_temperatures(res).savefig("temps.png", dpi=200)

# 自訂網路（例如熱真空艙試驗）
from thermal_sim.network import ThermalNetwork
net = ThermalNetwork("tvac")
net.add_node("plate", C=450.0, T0=293.15)
net.add_boundary("shroud", 100.0)            # 液氮腔壁 [K]
net.add_radiation("plate", "shroud", 0.85 * 0.01)
net.add_load("plate", 5.0)                    # 加熱片 5 W
r = net.transient(t_end=36000, dt=30)
```

## 檔案結構

```
thermal_sim/
  network.py      節點網路求解器（穩態 Newton、隱式 Euler/BDF2、輻射、加熱器、能量帳）
  viewfactors.py  視角因子（Howell C-11/C-14、平板-地球）、灰體封閉空間、蒙地卡羅
  orbit.py        圓軌道、β 角、地影、J2 進動、姿態
  environment.py  熱環境工況、地球球冠積分、軌道熱通量
  cubesat.py      立方衛星模型
  atmosphere.py   美國標準大氣 1976
  trajectory.py   火箭彈道
  aeroheating.py  Fay–Riddell、Sutton–Graves、DKR、Eckert、Taylor–Maccoll
  wall.py         多層壁面離散
  rocket.py       火箭熱模型
  correlation.py  試驗資料讀取、比對、Nelder–Mead 校準、雙生試驗
  flightdata.py   NASA TN D-888 飛行實測比對
  minxss.py       MinXSS-1 在軌實測比對
  validation.py   21 個驗證案例            report.py  HTML 報告
  showcase.py     結果展示頁（docs/）
  plotting.py     圖表                      gui.py     圖形介面
docs/             結果展示頁與驗證報告（GitHub Pages）
data/             公開實測資料（數位化，附來源說明）
examples/         設定檔、推力曲線範例、試驗資料格式
tests/            pytest
```

## 假設與限制

立方衛星
- 每片面板為單一等溫節點（面內溫差不計）；GUI 未提供展開式太陽能板（可用 API 加節點）。
- 圓軌道、模擬期間 β 角固定；圓柱陰影（不計半影）；反照率與地球紅外為全球均一值。
- 內部視角因子採「空箱體 Howell 值＋元件視為凸體」近似，再以輻射度法精確求解交換。
- 太陽電池效率固定；發電量自面板移除，元件功耗另行設定（電池充放電能量不追蹤）。

火箭
- 2-DOF 質點彈道、平地、無風；完全氣體空氣（約 M ≤ 6–7 適用，未含真實氣體效應）。
- 表面加熱為平板／圓錐工程關係式（Eckert 參考溫度＋Mangler 因子），轉捩以 Re_x 門檻判定；駐點速度梯度採修正牛頓近似。
- 每站位為壁厚方向 1-D 傳導（不計軸向傳導）；未模擬燒蝕、熱解或塗層剝離；鼻錐尖端 1-D 處理偏保守。

## 主要參考文獻

- D. G. Gilmore (ed.), *Spacecraft Thermal Control Handbook, Vol. I*, 2nd ed., Aerospace Press, 2002.
- J. H. Henninger, *Solar Absorptance and Thermal Emittance of Some Common Spacecraft Thermal-Control Coatings*, NASA RP-1121, 1984.
- B. J. Anderson, C. G. Justus, G. W. Batts, *Guidelines for the Selection of Near-Earth Thermal Environment Parameters for Spacecraft Design*, NASA/TM-2001-211221.
- J. R. Howell, *A Catalog of Radiation Heat Transfer Configuration Factors*.
- S. L. Rickman, *Introduction to Orbital Mechanics and Spacecraft Attitudes for Thermal Engineers*, NASA TFAWS.
- *U.S. Standard Atmosphere, 1976*, NOAA-S/T 76-1562.
- J. A. Fay, F. R. Riddell, *J. Aeronaut. Sci.* 25(2), 1958；K. Sutton, R. A. Graves, NASA TR R-376, 1971；R. W. Detra, N. H. Kemp, F. R. Riddell, *Jet Propulsion* 27, 1957.
- E. R. G. Eckert, *J. Aeronaut. Sci.* 22, 1955；J. D. Anderson, *Modern Compressible Flow*.
- H. S. Carslaw, J. C. Jaeger, *Conduction of Heat in Solids*, 1959；F. P. Incropera et al., *Fundamentals of Heat and Mass Transfer*.
- C. B. Rumsey, D. B. Lee, *Measurements of Aerodynamic Heat Transfer and Boundary-Layer Transition on a 15° Cone in Free Flight at Supersonic Mach Numbers up to 5.2*, NASA TN D-888, 1961.
- Special Metals Corp., *INCONEL alloy 600* data sheet（比熱隨溫度變化）。
- J. P. Mason, B. Lamprecht, T. N. Woods, C. Downs, *CubeSat On-Orbit Temperature Comparison to Thermal-Balance-Tuned-Model Predictions*, J. Thermophysics and Heat Transfer, 2018（MinXSS-1）。
