# QuantPulse-A — A 股多维度量化分析与衍生品情绪终端

> 🌐 **在线体验（免安装）**：[https://modelscope.cn/studios/scyscy123/QuantPulse-A2026](https://modelscope.cn/studios/scyscy123/QuantPulse-A2026)
>
> 💻 **Windows 桌面版下载（免装 Python，双击运行）**：[前往 Releases 页面下载 v1.0.0](https://github.com/shichaoyu2968-wq/QuantPulse-A/releases)

**QuantPulse-A** 是基于 Python 与 Streamlit 构建的轻量级现代量化金融终端，面向 A 股现货与场内 ETF 期权市场，覆盖**个股量价与风险画像**、**我的自选池实时看板**、**5 维度多因子综合评价模型**、**股票池异动监测与事件研究回测**、**时间序列计量诊断与 GARCH 波动率预测**、**期权 BSM 定价与 PCR 情绪研判**、**全市场 30 大类行业全景与板块评分**以及**策略选股（突破 / 超短一夜持股 / 波段）**八大核心模块。

---

## ✨ 项目亮点

- **纯在线真实行情 · 极速冷启动与自选持久化**：行情数据全程通过 `AkShare` 在线拉取，不建本地行情数据库；采用**动静分离**架构（全 A 股代码表 `get_stock_list()` 缓存 24h、自选池实时快照按需缓存 5m、日线缓存 1h）、**重型库延迟导入**（`statsmodels`/`arch`/`scipy` 按页加载）与 **5 线程并发拉取**；仅使用极简 `watchlist_config.json` 持久化用户自选股票代码，刷新/重启不丢失。
- **高可用在线数据源容错**：自动适配 AkShare 新旧版本接口，并在主行情源偶发限流或连接抖动时通过纯内存冷却机制无缝切换至 AkShare 官方在线备用源，同时统一成交量与换手率口径。
- **高内聚、可扩展的量化引擎架构**：
  - 异动监测引擎抽象出 `BaseAnomalyRule` 基类，所有指标基准均严格使用 `shift(1)` 消除前视偏差；
  - 期权定价引擎抽象出 `BasePricingModel` 基类，预留二叉树、蒙特卡洛等定价模型拓展接口；
  - 时间序列模块采用 `×100` 百分比尺度拟合 GARCH(1,1) 并内置多级数值收敛兜底策略。
- **现代暗色金融终端体验**：定制暗色金融终端视觉体系，遵循中国 A 股「红涨绿跌」配色规范，搭配 Plotly 全交互式联动图表（无节假日空档 K 线、收益分布直方图、正态拟合密度图、GARCH 预测区间、PCR 情绪仪表盘与波动率微笑曲线）。

---

## 📁 项目文件结构

```text
QuantPulse-A/
├── app.py              # Streamlit 主入口、终端样式注入、侧边栏路由与 8 大业务页面可视化
├── run_desktop.py      # Windows 桌面端启动入口（自动拉起本地 Streamlit 并打开默认浏览器）
├── data_loader.py      # AkShare 纯在线数据层（24h A股代码表/30大类行业映射 + 按需全市场快照 + 日线/期权并发拉取）
├── technical.py        # 技术指标（MA5/20/60、MACD）与风险画像指标（波动率、回撤、夏普、95% VaR）
├── scanner.py          # BaseAnomalyRule 抽象基类、3 大异动监测规则与 5/10/20 日事件研究（Event Study）
├── timeseries.py       # 对数收益率、ADF 平稳性检验、偏度/峰度/JB 检验、Hurst 指数与 GARCH(1,1) 预测
├── options_engine.py   # BasePricingModel 抽象基类、手写 BSM 定价与 5 大 Greeks、Brent IV 反解及 PCR 情绪评级
├── scoring_model.py    # 5 维度学术多因子综合评价引擎（0-100 分多空打分、手动调权归一化与当日评分缓存）
├── sector_engine.py    # 全市场 5500+ A 股向量化 4 维度截面评分与 30 大类行业聚合排序引擎
├── short_term_engine.py # 策略选股三合一引擎（突破选股 / 超短一夜持股 / 波段1周-1月），共用多源并发 K 线缓存与独立评分体系
├── requirements.txt    # Python 第三方依赖清单
├── .gitignore          # Git 忽略规则（自动排除 dist/build/*.exe/*.zip/watchlist_config.json 等）
└── README.md           # 项目说明文档
```
（注：首次运行后会自动在本地生成极简 `watchlist_config.json` 用于持久化自选股代码，已被 `.gitignore` 忽略、不提交至代码库。）

---

## 🧭 八大功能模块概览

1. **📈 个股量价与风险画像**
   - 基于全 A 股快照提供代码/中文名称双向模糊搜索（格式 `"600519 - 贵州茅台"`），顶部大号醒目展示标的现价与红涨绿跌涨跌幅，并提供 `⭐ 加入自选` / `✅ 已在自选（点击移出）` 一键联动按钮。
   - 展示最新价、涨跌幅、年化波动率、最大回撤、夏普比率与单日 95% 历史 VaR，并绘制交互式日 K 线（叠加 MA5/MA20/MA60）、成交量与可开关 MACD 副图。
2. **⭐ 我的自选池**
   - 通过 `st.session_state.watchlist` 维护自选股（默认预置 `600519`、`300750`、`600036`、`601318`），直接匹配 5 分钟全市场快照免逐只请求展示最新价、涨跌幅（红涨绿跌高亮）、涨跌额、成交额与换手率/PE。
   - 支持快捷模糊搜索添加、一键刷新行情快照，以及每只标的旁的 `📊 查看详情`（自动跳转个股 K 线页并加载）与 `🗑️ 移出` 操作。
3. **🏆 股票综合评价模型**
   - 基于 A 股实证文献重构「量 > 价」权重体系：**量能与资金流 (35%)、风险收益质量 (20%)、时间序列与波动率 (20%)、量价异动信号 (15%)、价格结构与反转 (10%)**，内置超跌均值回归修复与过热追高衰减机制，支持滑块实时调权归一化及一键恢复默认权重。
   - 自动读取「⭐ 我的自选池」生成每日最新评分排行榜（含进度条高亮、多空评级与核心驱动因子），下方提供全 A 股模糊搜索单股深度诊断（0–100 分多空仪表盘 + 5 维度雷达图 + 中文研判结论与分项明细）。
4. **🔍 股票池异动监测**
   - 默认自动对接「⭐ 我的自选池」，采用全 A 股代码/名称模糊搜索 `st.multiselect` 自由增删标的，并提供 `⭐ 一键重置为当前自选池` 与 `📋 载入 18 只沪深300核心池` 快捷按钮；支持滑块动态调整 **放量突破 N 日新高**、**MACD 金叉**、**单日波动率突破 K 倍标准差** 规则参数。
   - 带实时进度条逐股在线扫描，输出近期与全区间异动明细表、触发后未来 5/10/20 日事件研究胜率与均值收益卡片，以及按周期和规则筛选的 Plotly 收益分布直方图。
5. **📊 时间序列实验室**
   - 顶部内置 **⭐ 自选池快捷查看** 横向按钮栏（实时同步自选池增删，一键切换标的），同时提供全 A 股代码/名称模糊搜索下拉框随时分析池外标的。
   - 计算日对数收益率 ADF 单位根检验、偏度/超额峰度、Jarque-Bera 正态性检验及重标极差法（R/S）Hurst 指数，绘制收益率经验直方图叠加正态拟合曲线，并拟合 GARCH(1,1) 模型（正态 / 学生 $t$ 残差）预测未来 5 个交易日条件波动率。
6. **🎯 期权定价与情绪研判**
   - 在线拉取上证 50ETF（`510050`）与沪深 300ETF（`510300`）各到期月份实时期权链，计算成交量 PCR、持仓量 PCR、综合情绪评级、平值隐含波动率（ATM IV）与隐波偏度，绘制 PCR 情绪仪表盘与隐含波动率微笑曲线。
   - 内置交互式 BSM 期权定价与 Greeks 计算器（支持一键同步当前标的 ATM 参数），实时计算理论价格、时间价值、五大 Greeks 及价格-Delta 敏感度曲线。
7. **🏭 全市场行业全景**
   - 通过 `get_industry_mapping()`（24 小时内存缓存 + 8 线程并发）将全 A 股归类至 **30 个标准大类行业**（对齐申万一级行业体系），并与全市场实时快照严格左连接（未匹配及新股自动兜底归入「综合」，确保 30 行业成分总数严格等于全 A 股总数）。
   - 全市场 5,500+ 只股票基于截面字段纯向量化极速打分（**量能结构与资金承接 35% + 估值性价比 30% + 波动稳健度 20% + 价格结构与超跌反转 15%**，严格遵循「量 > 价」并克服单调追涨杀跌），支持在「等权平均」与「总市值加权」间实时切换，提供 Plotly 行业横向条形图 / Treemap 行业热力图、30 大行业排行榜与单行业全量成分股明细钻取，支持一键加自选或跳转个股 K 线与 5 维度深度评分。
8. **🔥 策略选股（突破选股 / 超短选股 / 波段选股）**
   - 顶部提供按需切换的三大实证量化策略子模块，共用腾讯/东财/新浪三源自动探测并发 K 线池与当日内存缓存（冷启动 ~5s，当日切换秒开），均提供暗色终端排行榜、90 日 Plotly K 线形态验证图、一键加自选与个股深度跳转：
   - **🚀 突破选股**：识别「🔥 突破回踩企稳」（长期横盘 + 放量突破 + 缩量回踩不破位）与「🚀 横盘放量首突」，以 4 维度 0–100 分「启动信号评分」排序并自动标注箱体上沿支撑位与放量突破日。
   - **⚡ 超短选股（一夜持股·T+1）**：基于近 3 年 236 只分层 A 股 128,362 股日无前视偏差回测，优选「🧊 破轨冰点低吸 + ⚡ 深乖离急杀低吸」尾盘均值回归策略（`N=3,151`，T+1 收盘胜率 **57.51%**、次日冲高 ≥0.5% 概率 **84.83%**，显著优于传统追涨「尾盘八步法」44.34%），配独立「超短信号评分」与布林下轨/次日止盈止损参考线。
   - **🌊 波段选股（1周–1月）**：融合学术界 A 股 20 日反转与地量低换手效应（Liu-Stambaugh-Yuan 2019 *JFE*）及布林下轨重返首阳，实现「📉 地量超跌反转（左侧）」与「🌅 下轨企稳首阳（右侧）」双引擎（`N=4,639`，5日胜率 **55.1%** / 10日 **57.6%** / 20日胜率 **62.3%**、20日均收益 **+5.65%**、盈亏比 **1.64**），配独立「波段信号评分」与布林通道 + 5日/20日地量均量线验证图。

---

## 📐 核心金融与计量公式

### 1. 收益率与风险画像指标

- **日简单收益率与对数收益率**：

```math
R_t = \frac{P_t - P_{t-1}}{P_{t-1}}, \qquad r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)
```

- **年化波动率**（以每年 252 个交易日折算）：

```math
\sigma_{\text{ann}} = \sqrt{252} \cdot \sqrt{\frac{1}{N-1}\sum_{t=1}^{N}(R_t - \bar{R})^2}
```

- **最大回撤（Max Drawdown）**：

```math
\text{MDD} = \min_{t \in [1, N]} \left(\frac{P_t}{\max_{1 \le s \le t} P_s} - 1\right)
```

- **年化夏普比率（Sharpe Ratio）**（默认无风险利率 `r_f = 2.0%`）：

```math
\text{Sharpe} = \frac{\bar{R} - r_f / 252}{\sigma_R} \cdot \sqrt{252}
```

- **单日 95% 历史在险价值（Historical VaR）**：

```math
\text{VaR}_{95\%} = Q_{0.05}\left(\lbrace R_t \rbrace_{t=1}^{N}\right)
```

---

### 2. 事件研究（Event Study）

对于第 $i$ 次异动触发事件（触发日索引为 $t_i$），其后第 $h \in \lbrace 5, 10, 20 \rbrace$ 个交易日的持有期收益率及样本统计量定义为：

```math
R_{i, h} = \frac{P_{t_i + h}}{P_{t_i}} - 1, \qquad \overline{R}_h = \frac{1}{M_h}\sum_{i=1}^{M_h} R_{i, h}, \qquad \text{WinRate}_h = \frac{1}{M_h}\sum_{i=1}^{M_h} \mathbb{I}(R_{i, h} > 0)
```

---

### 3. 时间序列检验与 GARCH(1,1)

- **ADF 单位根检验回归方程**：

```math
\Delta r_t = \alpha + \gamma r_{t-1} + \sum_{k=1}^{p} \delta_k \Delta r_{t-k} + \varepsilon_t
```

原假设 $H_0: \gamma = 0$（存在单位根 / 非平稳），若 $p < 0.05$ 则拒绝原假设，判定对数收益率序列平稳。

- **Hurst 指数（重标极差法 R/S）**：

```math
\mathbb{E}\left[\frac{R(n)}{S(n)}\right] \propto n^{H}
```

通过对 $\ln\overline{(R/S)_n}$ 关于 $\ln n$ 做线性回归估计斜率 $H$：$H > 0.55$ 偏向趋势持续，$H < 0.45$ 偏向均值回归，$H \approx 0.50$ 近似随机游走。

- **GARCH(1,1) 条件方差与多步预测**：

```math
r_t^{(\%)} = 100 \cdot r_t = \mu + \varepsilon_t, \qquad \varepsilon_t = \sigma_t z_t
```

```math
\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2 \quad (\omega > 0,\ \alpha \ge 0,\ \beta \ge 0,\ \alpha + \beta < 1)
```

未来 $k$ 步条件方差递推预测（当 $\alpha + \beta < 1$ 时收敛至长期无条件方差 $\bar{\sigma}^2 = \frac{\omega}{1 - \alpha - \beta}$）：

```math
\mathbb{E}_T[\sigma_{T+k}^2] = \bar{\sigma}^2 + (\alpha + \beta)^{k-1}\left(\mathbb{E}_T[\sigma_{T+1}^2] - \bar{\sigma}^2\right)
```

---

### 4. Black-Scholes-Merton 定价、Greeks、隐含波动率与 PCR

设标的现价 $S$、行权价 $K$、剩余到期时间 $T$（年）、无风险利率 $r$、连续股息率 $q$（默认 0）、年化波动率 $\sigma$：

```math
d_1 = \frac{\ln(S/K) + \left(r - q + \tfrac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}
```

- **欧式认购（Call）与认沽（Put）理论价格**：

```math
C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)
```

- **五大希腊字母（Greeks）**（其中 $\phi(\cdot)$ 为标准正态密度函数，Vega 与 Rho 按变动 1% 展示，Theta 按自然日折算）：

```math
\Delta_{\text{call}} = e^{-qT}N(d_1), \qquad \Delta_{\text{put}} = e^{-qT}\left(N(d_1)-1\right)
```

```math
\Gamma = \frac{e^{-qT}\phi(d_1)}{S\sigma\sqrt{T}}, \qquad \nu_{1\%} = \frac{S e^{-qT}\phi(d_1)\sqrt{T}}{100}
```

```math
\Theta_{\text{call, day}} = \frac{1}{365}\left(-\frac{S e^{-qT}\phi(d_1)\sigma}{2\sqrt{T}} - rKe^{-rT}N(d_2) + qSe^{-qT}N(d_1)\right)
```

```math
\rho_{\text{call}, 1\%} = \frac{K T e^{-rT} N(d_2)}{100}, \qquad \rho_{\text{put}, 1\%} = -\frac{K T e^{-rT} N(-d_2)}{100}
```

- **隐含波动率（IV）数值反解**：在无套利价格边界内，利用 `scipy.optimize.brentq` 求解方程

```math
V_{\text{BSM}}(S, K, T, r, \sigma_{\text{IV}}) - V_{\text{market}} = 0
```

- **PCR 市场情绪指标**：

```math
\text{PCR}_{\text{vol}} = \frac{\sum \text{Vol}_{\text{put}}}{\sum \text{Vol}_{\text{call}}}, \qquad \text{PCR}_{\text{oi}} = \frac{\sum \text{OI}_{\text{put}}}{\sum \text{OI}_{\text{call}}}, \qquad \text{PCR}_{\text{composite}} = \frac{\text{PCR}_{\text{vol}} + \text{PCR}_{\text{oi}}}{2}
```

---

## 🚀 本地运行步骤

### 1. 环境要求
- Python `3.10+`（推荐 `3.11` / `3.12`）
- 可访问互联网（用于通过 AkShare 实时拉取 A 股与上交所 ETF 期权链行情）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 启动终端

```bash
streamlit run app.py
```

启动后浏览器将自动打开 `http://localhost:8501`，即可通过左侧导航栏切换八大分析模块。

### 4. Windows 桌面版运行与自行打包（`.exe`）

- **直接下载使用（推荐）**：前往本仓库 [Releases 页面](https://github.com/shichaoyu2968-wq/QuantPulse-A/releases) 下载 `QuantPulse-A-Windows.zip`，解压后双击 `QuantPulse-A\QuantPulse-A.exe` 即可自动启动本地服务并打开浏览器，无需安装 Python。
- **从源码自行打包**（基于 `run_desktop.py` 与 PyInstaller `--onedir` 模式）：

```bash
pip install pyinstaller
python -m PyInstaller --clean --noconfirm --onedir --name QuantPulse-A `
  --add-data "app.py;." --add-data "data_loader.py;." --add-data "technical.py;." `
  --add-data "scanner.py;." --add-data "timeseries.py;." --add-data "options_engine.py;." `
  --add-data "scoring_model.py;." --add-data "sector_engine.py;." `
  --add-data "short_term_engine.py;." `
  --collect-all streamlit --collect-all akshare --collect-all plotly `
  --collect-all arch --collect-all statsmodels --collect-all scipy `
  --copy-metadata streamlit --copy-metadata akshare --copy-metadata plotly `
  --copy-metadata arch --copy-metadata statsmodels --copy-metadata scipy `
  run_desktop.py
```

打包完成后双击 `dist/QuantPulse-A/QuantPulse-A.exe` 即可运行，自选股列表将自动持久化在 `.exe` 同级目录的 `watchlist_config.json` 中。

---

## ⚠️ 说明与免责声明

- 本项目数据均来自公开在线行情接口（经由 AkShare 封装）并仅在应用内存中做短期缓存，不落盘存储任何行情文件。
- 所有技术指标、事件研究回测、GARCH 波动率预测及期权情绪研判结果仅用于量化学习与研究参考，**不构成任何投资建议**。
