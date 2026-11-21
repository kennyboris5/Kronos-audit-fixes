# Kronos 官方公开仓库 · 问题分层审计报告

### A Three-Layer Audit of the Official Kronos Repository

> **审计对象**：Kronos 论文配套的官方公开代码仓库（GitHub `master` 分支 ZIP 快照，本地目录 `Kronos-master/`，下载于 2026-11-19，仓库内无 `.git`，文件时间戳 2026-04-13）。
> **报告版本**：v1.0 / 2026-11-19
> **行号基准**：**全部指向上述官方原版快照**，未指向任何本地修改过的副本。
> **证据类型**：静态代码审读 + 轻量前向数值探针 + 完整离线 walk-forward 回测 + 项目内论文 PDF 文本核对。
> **声明**：本仓库为论文作者公开发布的官方仓库。本文按「问题所在的层次」分为三块，不按「官方 / 第三方」划分——示例、微调 CSV 链路、WebUI 均为该官方仓库的组成部分。

---

## Abstract (EN)

This report classifies all findings from a static and empirical audit of the **official** Kronos repository into three layers: (1) examples and demo artefacts, (2) the repository code itself (including the fine-tuning pipelines), and (3) the model / methodology itself. Within each layer, findings are separated into those that **affect the final result** — defined as changing model outputs, trained weights, or evaluation metrics and conclusions — and those that **do not**.

Key conclusions: the widely discussed "Z-score look-ahead bias" does **not** exist in the official core paths (`model/kronos.py`, `finetune/dataset.py`, `finetune/qlib_test.py`); it does exist, verifiably, in the `finetune_csv/` fine-tuning pipeline, where normalization statistics are computed over a window that contains the future prediction target, contaminating both training labels and validation-based checkpoint selection. The single most consequential engineering defect is that `KronosPredictor` never calls `.eval()`, so the public API runs inference with 20% dropout active and, independently, with a cross-attention causal flag that restricts decoding to `context[0]`. Finally, after all fixable code defects are repaired, empirical next-day walk-forward tests on 000001.SZ show **44.9%–46.7% directional accuracy with negative RankIC**, below a naive momentum baseline (53.3%) — a limitation of the model and problem formulation, not a bug.

---

## 0. 阅读前须知

### 0.1 三块的划分口径

| 块 | 目录范围 | 定义 | 是否可通过改代码消除 |
|---|---|---|---|
| **① 示例层** | `examples/**`、`finetune_csv/examples/**`、`webui/prediction_results/**` | 演示脚本、回测示例、结果图与历史预测存档 | 是（示例可删除或重写） |
| **② 代码本身** | `model/**`、`finetune/**`、`finetune_csv/*.py`、`webui/app.py`、`webui/run.py`、`tests/**` | 官方仓库的核心实现、训练/评估链路、服务端代码 | 是（属于实现缺陷） |
| **③ 模型本身** | 架构设计、输入表示、预训练范式、能力边界、论文评估口径 | 决定「可不可以预测」的根本限制 | **否**，不是 bug |

> 「模型本身的缺陷」在本报告中指 **能力边界与方法论限制**，例如：只吃历史 OHLCV 而无外生感知时，收益方向的可预测性上限；绝对价格 z-score 表示带来的均值回归偏差；多次采样集成能否产生方向信号。这些不是实现错误。

### 0.2 「影响最终结果」的判定口径

**计入「影响」**：会改变模型输出数值、使输出不再是模型的真实预测、污染训练权重或 checkpoint 选择、污染评测指标、或改变对评测结论的解读。

**计入「不影响」**：只导致崩溃/异常而不产生错误数值、纯展示与命名、未触发的潜在隐患、安全类漏洞（影响系统安全但不改变预测数值）、设计选择与口径澄清、以及经实测证伪的质疑。

> ⚠️ 「不影响最终结果」**不等于「无需处理」**。第 3.2 节列出的 WebUI 安全漏洞属于高危，只是它不改变预测数值，故按本报告的分类轴归入此处。

### 0.3 证据分级

| 标记 | 含义 |
|---|---|
| `[CODE]` | 可由官方原版代码直接证明，附 `文件:行号` |
| `[NUM]` | 数值实验实测（本地权重、CPU、离线） |
| `[PAPER]` | 项目内论文 PDF（arXiv 2508.02739v1）文本核对 |
| `[INFER]` | 基于上述证据的推断，非直接观测 |

### 0.4 与 2026-11-11 版静态审计「19 项」的计数差异

早期审计报告清点出 **19 个影响预测结果的独立缺陷点**。本版按三块重构后，计入「影响最终结果」的共 **26 项**，差异有明确来源：

1. **撤回 1 项**：原 #5「缺 volume/amount 被静默补 0」判定有误。经复核，论文 Appendix B / D 明确把「量价缺失时仅靠 OHLC 预测」写为设计目标与正则化机制，且 `tokenizer/config.json` 固定 `d_in=6`、维度不可减少，补 0 是**分布内输入**。详见 4.2。真正成立的是 B5：只缺 `volume` 时把**已有的真实 `amount` 也清零**。
2. **新增 2 项**：B8（`predict()` 不校验输入是否含未来数据）、B9（两套微调链路特征列顺序/语义不一致且无校验），此前作为「条件性」或「附带」描述，本版独立计点。
3. **新增 6 项**：第 ③ 块「模型本身」的能力边界，此前放在论文宣称核验章节，未计入缺陷清点。

即 `19 − 1 + 2 + 6 = 26`。

---

## 1. 总览矩阵

| | **影响最终结果** | **不影响最终结果** |
|---|---|---|
| **① 示例层** | **9 项**：负标签切片、硬编码调整因子、中心平滑、随机成交量、随机游走伪回测、随机合成历史、链式赋值失效、前复权口径、节假日未剔除 | **4 类**：静态结果产物、可视化选择、命名与文案、官方示例中的正确写法对照 |
| **② 代码本身** | **11 项**：未 `.eval()`、`is_causal` 只看 `context[0]`、归一化窗口不对齐、`top_p` 被忽略、真实 `amount` 被清零、**`finetune_csv` 全窗口 Z-score 未来函数**、`qlib_test` 信号停留 z 空间、输入边界未校验、特征列无校验、WebUI 取最老 400 行、默认超参与 Table 6 不一致 | **6 类**：崩溃型 API、未触发的潜在缺陷、WebUI 高危安全漏洞、回归测试盲区、合法的前向填充、UI 标注与文案 |
| **③ 模型本身** | **6 项**：低 SNR 方向不可预测、绝对价格 z-score 均值回归偏差、多次采样集成无效、全 horizon 方向准确率贴随机地板、参数量不解决方向、论文指标口径与基线选择影响结论解读 | **7 类**：tokenizer 因果性质疑（已证伪）、「5% dropout」误读、推理 dropout 论文未写、无 volume/amount 输入（官方说法成立）、日历特征非未来函数、论文主表格评估代码未开源、语料基准污染风险不可判定 |

**合计：影响最终结果 26 项，不影响最终结果 17 类。**

---

## 2. 第一块：示例层（Examples）

**范围**：`examples/` 下 11 个 Python 脚本、`examples/yuce/`（5 份 JSON 报告 + 1 个回测脚本）、`finetune_csv/examples/`（5 张 PNG）、`webui/prediction_results/`（29 份历史预测结果 JSON）。

**归属说明**：这些文件属于官方公开仓库本体，不是第三方代码。

### 2.1 影响最终结果（9 项）

| # | 缺陷 | 位置（官方原版 `文件:行号`） | 如何改变最终结果 | 触发 |
|---|---|---|---|---|
| A1 | `df.loc[-lookback:]` 负标签切片返回**全量** DataFrame（pandas 2.2.2、RangeIndex 0..999 实测：`.loc[-400:]` → 1000 行，`.iloc[-400:]` → 400 行） | `examples/prediction_akshare_2024-2025.py:427,428,465`；`examples/prediction_new.py:1198,1199,1229,1243`；`examples/prediction_new_GUI.py:1203,1204,1236,1258,1273` | μ/σ 覆盖全序列而非末尾 400 行；若 DataFrame 含真实未来（回测/选区间场景）即直接构成**推理期未来函数**；同时 tokenizer 需编码上千 token 而上下文只取末 512 | 必现 `[CODE][NUM]` |
| A2 | 硬编码 `adjustment_factor`（钳位 0.85~1.15，权重 25/25/20/10/20，含 `expected_cuts_2025=2` 等主观宏观假设）乘整个预测价格序列 | `examples/prediction_new.py:559,560,720,734,745,757-823`；`examples/prediction_new_GUI.py:854,1340,1353,1357,1369-1421` | 最终展示的「预测」被人为上下调最多 15%，**不再是模型输出**，且不可复现、不可归因 | 必现 `[CODE]` |
| A3 | `center=True` 滚动平均平滑作用于预测序列，并叠加人为趋势因子 | `examples/prediction_new_GUI.py:1016-1017`（及后续趋势叠加） | 用相邻预测值（含**后续点**）重写当前点，形态被重绘 | 必现 `[CODE]` |
| A4 | 预测成交量逐点乘 `0.8 + 0.4 * np.random.random(...)` 随机因子 | `examples/prediction_new_GUI.py:1031-1032` | volume 通道被随机化，结果不可复现 | 必现 `[CODE]` |
| A5 | 名为「历史回测」的脚本，`simple_prediction()` 实为 `np.random.normal(0, avg_volatility)` 随机游走，**完全未调用 Kronos**；「预测准确率」定义为 `abs_error_pct < 0.05`（5% 容差） | `examples/yuce/historical_backtest.py:57-118`，核心 `:98`，指标定义 `:112` | 输出的全部「预测值 / 准确率 / 收益」与模型能力无关，属误导性评估 | 必现 `[CODE]` |
| A6 | 真实行情抓取失败时静默回退 `np.random` 合成历史 K 线；另有脚本批量生成随机 K 线 CSV | `examples/prediction_new.py:128-183`；`examples/prediction_new_GUI.py:430-485`；`examples/get_date_new.py:398-489`；`examples/get_akshare_date_2024-2025_x.py:393-485` | 输入是随机游走而非真实行情，输出表面正常但无意义，且调用方不易察觉 | 条件 `[CODE]` |
| A7 | chained assignment 写入副本：`adjusted_df.iloc[idx][col] = ...`、`validated_df.iloc[i][col] = ...` | `examples/prediction_new_GUI.py:1098,1131` | 「节后调整」「价格合理性修正」静默失效，实际输出与代码意图不符（`:1129` 附近另有随机修正因子） | 必现 `[CODE]` |
| A8 | `adjust="qfq"` 前复权行情喂入不复权口径的预训练模型 | `examples/prediction_new.py:38`；`examples/prediction_new_GUI.py:340,398`；`examples/get_date_new.py:200`；`examples/get_akshare_date_2024-2025_x.py:216` | 除权跳变被抹平，输入分布与预训练不一致 | 必现 `[CODE]` |
| A9 | 未来日期用 `pd.bdate_range` 生成，未剔除 A 股节假日 | `examples/prediction_cn_markets_day.py:115`；另见 `prediction_new.py:128`、`prediction_new_GUI.py:430`、`get_date_new.py:398`、`get_akshare_date_2024-2025_x.py:393` | `weekday/day/month` 时间特征整体错位；模型对日历特征敏感 | 必现 `[CODE]` |

> A1 与 B8 存在联动：示例传入全量（甚至含未来）的 DataFrame，而 `predict()` 不校验输入边界，二者叠加才把「统计量口径漂移」升级为「推理期未来函数」。按可独立触发的缺陷点分别计数。

### 2.2 不影响最终结果（4 类）

| 类别 | 内容 | 说明 |
|---|---|---|
| 静态结果产物 | `examples/yuce/*.json`（5 份）、`webui/prediction_results/*.json`（29 份）、`finetune_csv/examples/*.png`（5 张） | 存档与图片，不参与任何计算，不改变新一次预测的数值 |
| 可视化选择 | `examples/prediction_wo_vol_example.py:10-20` 只绘制 close、不绘制 volume | 与官方「无量价输入只看价格通道」的设计一致（见 4.2），不改变数值 |
| 命名与文案 | 脚本名「historical_backtest」、报告标题、「准确率」措辞 | 影响读者对结论的判断，但不改变代码产出的数值。A5 的伪造预测本身已计入影响项 |
| 官方文档与引用 | `README.md:206,211,214` 对示例的引用、`finetune_csv/README*.md`、`webui/README.md` | 文档层 |

### 2.3 本块排除项（明确不构成缺陷）

- `examples/prediction_example.py:55` 使用 `df.loc[:lookback-1, ...]`，是**正确**的标签切片写法，与 A1 形成对照。`[CODE]`
- `examples/prediction_batch_example.py`、`examples/prediction_wo_vol_example.py` 未发现同类缺陷。`[CODE]`

---

## 3. 第二块：仓库代码本身（含微调链路）

**范围**：`model/kronos.py`、`model/module.py`、`finetune/*.py`、`finetune_csv/*.py`、`webui/app.py`、`webui/run.py`、`tests/**`。

### 3.1 影响最终结果（11 项）

| # | 缺陷 | 位置（官方原版 `文件:行号`） | 如何改变最终结果 | 触发 |
|---|---|---|---|---|
| **B1** | `KronosPredictor.__init__` 只有 `.to(device)`，**没有 `.eval()`**。`nn.Module` 默认 `training=True`，故 12 层 FFN/残差路径的 0.2 dropout 在推理时持续生效 | `model/kronos.py:505-506`；权重 `config.json`（`ffn_dropout_p=0.2, resid_dropout_p=0.2, n_layers=12`）；dropout 生效点 `model/module.py:354,398` | 输出带随机噪声且不可复现；实测 logits `training` vs `eval` 平均绝对差 **0.783**、最大 **3.898**，足以改变 multinomial 采样路径 | 必现 `[CODE][NUM]` |
| **B2** | 交叉注意力 `is_causal_flag = self.training`；`decode_s2()` 中 `q_len=1, k_len=L`，causal 掩码使输出只能看到 `v[0]`（最老的那个 token），近期历史全部丢失 | `model/module.py:387,393,452-461`；`model/kronos.py:310-328` | 与 B1 **同源**（都因缺 `.eval()`）但机制独立、后果更重：实测 SDPA `q_len=1,k_len=8` 下 `is_causal=True` → `v[0]`，`False` → 全窗口均值；模块级 training/eval 输出最大差 **0.696** | 必现 `[CODE][NUM]` |
| **B3** | 推理归一化窗口长度与训练不对齐：`predict()` 对**调用方传入的整个 DataFrame** 求 μ/σ，训练固定 `lookback_window=90` | `model/kronos.py:544,629`；`finetune/config.py:21`；官方示例传入 400 行 | 同一价格序列在不同窗口长度下 z 值不同，输入分布漂移 | 必现 `[CODE]` |
| **B4** | `top_k_top_p_filtering` 在 `top_k > 0` 分支提前 `return logits`，`top_p` 被完全忽略 | `model/kronos.py:352` | 同时设置 `top_k` 与 `top_p` 时采样分布与预期不符；论文 Table 6 的 `top-p=0.90` 在此路径失效 | 条件（默认 `top_k=0` 不触发）`[CODE]` |
| **B5** | 「缺 `volume`」分支无条件把 `amount` 也置 0；若调用方提供了**真实 `amount`** 只缺 `volume`，真实值被静默覆盖，且第二个估算分支因 `amount` 已存在而不再执行 | `model/kronos.py:529-530,532`；`model/kronos.py:606-607,609` | 量价信息无谓丢失并污染归一化；纯 pandas 复现实测 `amount = 1,234,567 → 0` | 条件 `[CODE][NUM]` |
| **B6** | **`finetune_csv` 全窗口 Z-score 未来函数**：`self.window = lookback_window + predict_window + 1` 含预测目标，却对**整段**求 `np.mean(x)/np.std(x)` | `finetune_csv/finetune_base_model.py:33,118-127`（核心 `:125`）；训练集/验证集均走同一 Dataset：`:185,197`；链路复用 `finetune_csv/finetune_tokenizer.py:20,97,109` 与 `finetune_csv/train_sequential.py:15` | **预测标签本身参与了归一化统计量的计算**，模型可间接获知「未来区间相对历史的均值/波动水平」这一预测时点不可知的信息；val loss 受未来标签影响并决定 best checkpoint，**模型选择被污染**。修复前所有由此链路产出的 checkpoint 与指标需作废重跑 | 条件（使用 `finetune_csv/` 微调时必现）`[CODE][NUM]` |
| **B7** | 评估路径 μ/σ 在 `Dataset.__getitem__` 内算完即丢弃，返回 tuple 不含统计量；脚本直调 `auto_regressive_inference` 绕过 `predict()` 的反标准化 | `finetune/qlib_test.py:85-89`（返回 tuple `:89`）、`:267-281`（`last_day_close` 与 `preds` 同为 z 空间） | 回测信号永久停留在 **z 空间**，被各股自身 σ 隐式缩放，横截面不可比；与论文式 (11) 的 `r̂ = p̂_{t+H}/p_t − 1` 不是同一个量。「不是忘了反标准化，而是统计量在 Dataset 边界上就丢失了」 | 必现 `[CODE]` |
| **B8** | `predict()` 只检查列名与 NaN，**不检查传入的 `df` 是否只含历史** | `model/kronos.py:519-547`（`predict_batch` 同理 `:562-629`） | 调用方一旦传入含真实未来的 DataFrame，μ/σ 立即吸收未来 → 推理期未来函数。与 A1 联动 | 条件 `[CODE]` |
| **B9** | 两套链路特征列顺序与语义不一致，且无一致性校验；`tokenizer/config.json` 固定 `d_in=6` | `finetune/qlib_data_preprocess.py:22` = `['open','close','high','low','volume','vwap']`；`finetune_csv/finetune_base_model.py:40` = `['open','high','low','close','volume','amount']` | 错序会被静默当作不同特征学习；`close` 与 `high` 位置互换、`vwap` 与 `amount` 语义不同 | 条件 `[CODE]` |
| **B10** | WebUI「Use latest data」分支实际取 `df.iloc[:lookback]`（数据集**最开头**的 400 行），却把后段标为 `actual` | `webui/app.py:468-469`（另时间区间分支 `:454-455`） | 输入历史段完全错误，预测基于过期行情；「预测 vs 实际」退化为历史区间内的自比 | 必现 `[CODE]` |
| **B11** | 公开 API 默认推理超参与论文 Table 6 的预测类任务配置不一致 | `model/kronos.py:519,562` 默认 `T=1.0, top_p=0.9, sample_count=1`；论文 Table 6 = `T=0.6, top-p=0.90, N=10` | 温度偏高、且少了 10 条采样路径的集成平均；论文正文与 Figure 7 说明 IC/RankIC 随 N 增大而提升。属配置/文档不一致，非崩溃型缺陷 | 必现 `[CODE][PAPER]` |

### 3.2 不影响最终结果（6 类）

| 类别 | 内容 | 位置 | 说明 |
|---|---|---|---|
| 崩溃型 API | `calc_time_stamps` 只接受 `pd.Series`，传 `pd.DatetimeIndex` 直接 `AttributeError`（`.dt` 访问器） | `model/kronos.py:472-479` | 抛异常，**不产生错误数值**；属文档契约与实现不符 |
| 未触发的潜在缺陷① | `key_padding_mask`（0/1）被当作 additive float mask 直接相加，padding 位置只被加了常数偏置、未被屏蔽 | `model/module.py:339-343,381-382` | 当前训练/推理均不传 mask，**未触发** |
| 未触发的潜在缺陷② | `soft_entropy=False` 时 `avg_prob` 未定义即在 return 字典中引用 → `UnboundLocalError` | `model/module.py:109-129` | 默认 `soft_entropy=True`，**未触发** |
| **WebUI 高危安全漏洞** | `debug=True` + `host='0.0.0.0'`（Werkzeug 调试器 RCE/公网暴露）；客户端 `file_path` 未经校验直接喂 `pd.read_csv`（任意文件读取 / 路径穿越）；`CORS(app)` 通配；非 JSON 请求 500 | `webui/app.py:25,78-84,345-346,708`；`webui/run.py:82` | **高危，但改变的是系统安全性而非预测数值**，故按本报告分类轴置于此处。已实测边界：合法路径 200，`/etc/passwd`、相对穿越、目录外绝对路径均 400，恶意 `Origin` 无 CORS 头 |
| 回归测试盲区 | golden regression 全部显式 `.eval()`，锁定的是「正确模式」结果，因此永远无法发现 B1 | `tests/test_kronos_regression.py:64-65,100-101`；`finetune/qlib_test.py:211-212`；`tests/data/generate_regression_output.py:49-50` | 覆盖盲区，不改变数值 |
| 合法实现 / 展示层 | `fillna(ffill)`、前收填开盘（仅用过去信息）；WebUI "actual" 标注与 UI 文案 | — | 不改变数值 |

### 3.3 本块排除项（经核查不成立）

- **官方核心三条 Z-score 路径无未来函数**：`model/kronos.py:544-556`（`predict()`）、`:629-657`（`predict_batch()`）统计量只来自调用方传入的历史且标准化/反标准化对称；`finetune/dataset.py:107-117` 注释明确 `strictly on the lookback window (past data) to prevent future data leakage`，实现为 `past_x = x[:past_len]`；`finetune/qlib_test.py:80-89` 仅对 `context_df` 求 μ/σ。`[CODE]`
- `finetune/train_predictor.py:104-105` 为标准 next-token 错位（`[:, :-1]` / `[:, 1:]`），验证阶段 `:135` 调用 `model.eval()`，无 teacher-forcing 泄漏。`[CODE]`
- `calc_time_stamps` 使用未来日期的 `minute/hour/weekday/day/month`：日历是**外生已知信息**，不是未来函数。`[CODE][INFER]`
- `module.py:349` 自注意力硬编码 `is_causal=True`，encoder/decoder 均因果，是防泄漏保护而非缺陷。`[CODE][NUM]`
- 初版报告曾推测「`is_causal=True` 与显式 `attn_mask` 冲突报错」——**实测不成立**：PyTorch 2.5.1 下两者共存不报错且因果仍生效。`[NUM]`

### 3.4 关于「Z-score 未来函数」的分层裁定（本节回应社区质疑）

| 路径 | 裁定 | 依据 |
|---|---|---|
| `model/kronos.py`、`finetune/dataset.py`、`finetune/qlib_test.py`（官方核心） | **不成立** | 统计量只来自历史 context（3.3） |
| `finetune_csv/` 整条微调链路（B6） | **确凿成立** | 窗口 `lookback + predict + 1` 含未来目标，`:125` 对整段求 μ/σ；验证集同 Dataset，污染 val loss 与 checkpoint 选择 |
| `predict()` 输入边界（B8）+ 示例负标签切片（A1） | **条件成立** | 取决于调用方是否传入含真实未来的 DataFrame |
| tokenizer 因果性 | **不成立** | 实测扰动末位，前 19 步 s1/s2 indices 完全相同、`forward()` 重构最大差 0.0；仅末位变化 5.179 |

**泄漏幅度量化**（`lookback=90, predict=10`，458 个窗口，项目内 000001.SZ 真实日线纯数值验证，`[NUM]`）：

| 指标 | 中位数 | 90 分位 | 最大 |
|---|---|---|---|
| `\|Δmean\| / std_past`（全窗口 vs 仅历史） | 0.1353 | 0.2673 | 0.7722 |
| `\|Δstd\| / std_past` | 0.0453 | 0.2269 | 1.4293 |

> 结论：并非可忽略的数值噪声，趋势段与波动突变段偏移最大，恰是最有价值的训练样本。该验证仅量化两种归一化口径的偏移幅度，不涉及模型推理。

---

## 4. 第三块：模型本身（能力边界，不是 bug）

**本块不是缺陷清单**。计入「影响最终结果」，是因为这些限制**决定了预测结果的上限与解读**，且**无法通过修改仓库代码消除**。

### 4.1 影响最终结果（6 项）

| # | 限制 | 证据 | 性质 |
|---|---|---|---|
| **C1** | 纯历史 OHLCV 输入、无舆情/情绪/基本面等外生变量，收益方向的**可外推成分天然接近噪声地板** | 次日 walk-forward 实测方向准确率 **44.9%**（T=0.01, 89 切点）/ **46.7%**（T=0.6, N=1, 90 切点），均低于 50% 随机线；收益相关性 **−0.084**；RankIC **−0.062** | `[NUM][INFER]` 问题本身的信息上限 |
| **C2** | 对**绝对价格水平**逐列做 z-score（而非对收益率/差分），推理时 `preds = z·σ + μ` 使输出被锚定在「历史窗口均值 ± k 倍历史标准差」，而非从最新收盘价 `p_t` 增量外推 → 趋势段结构性**均值回归偏差** | 早期实测 h=1：Kronos MAPE **4.23%** vs「明天=今天」朴素基线 **1.26%**；5/10/20 日分别 9.61%/11.41%/13.39% vs 2.85%/4.16%/5.92%（该次已手动 `.eval()`，与 B1 无关） | `[CODE][NUM]` 输入表示层设计选择 |
| **C3** | 多次采样集成（论文称 IC/RankIC 随 N 提升）在**次日单步 + 单标的**上未复现 | T=0.6、90 切点、每切点 30 样本：N=1 → 46.7% / RankIC −0.062；N=10 → 42.2% / −0.090；N=30 → 43.3% / −0.111；MAE 仅 0.658 → 0.633。取均值只削减方差、把预测塌缩向 0 收益，不产生方向信号 | `[NUM]` 论文 Figure 7 的正效应通常来自多步长整条路径集成，需 `pred_len>1` 另验 |
| **C4** | 方向准确率在**所有 horizon** 都趴在 45–50% 随机地板，**非单调衰减** | h=1 **44.9%** → h=3 **50.6%** → h=5 **47.2%** → h=10 **48.3%** → h=20 **44.9%**。真正结论不是「预测太久才退化」，而是**连次日都没有稳定方向信号** | `[NUM]` 此处修正早期报告「越远越接近瞎蒙（单调递减）」的误读 |
| **C5** | 增大参数量 / 微调不解决方向可预测性 | 论文 scaling 曲线提升的是 RankIC；而 C1（市场 SNR）、C2（输入表示）、C4（无方向信号）均不随参数量消失。Table 17 return forecasting 三个规模 0.0477 / 0.0468 / 0.0532，未稳定超越最佳非 Kronos 基线 0.0533 | `[PAPER][INFER]` 推断，非直接观测 |
| **C6** | 论文评估口径影响结论解读：衡量的是**横截面 IC/RankIC**，不是单标的次日方向准确率或价格误差；摘要的 +93% 是相对 `Best Baseline RankIC ≈ 0.0138` 的弱基线，绝对增量约 0.01~0.02 | 论文摘要、Figure 7、Table 17；Table 8 日线任务 `lookback=40, horizon=12`，而常见示例用 400/120 | `[PAPER]` 口径差异，不是实现错误 |

**实测汇总（全部离线、修复后推理路径、本地 Kronos-base 权重）**

| 实验 | 配置 | 方向准确率 | RankIC / corr | 误差 | 对照基线 |
|---|---|---|---|---|---|
| 次日 walk-forward（贪心） | T=0.01，400 回看，89 切点，步长 25 | 44.9% | corr −0.084 | MAPE 4.14% / MAE 0.652 | 动量基线 44.9% |
| 次日 walk-forward（论文采样） | T=0.6, top-p=0.90, N=1 | 46.7% | RankIC −0.062 | MAE 0.658 | 动量基线 **53.3%**, RankIC **+0.177** |
| 多样本集成 N=30 | 同上，30 样本取前 N 均值 | 43.3% | RankIC −0.111 | MAE 0.633 | 同上 |
| 20 日 horizon | 45 切点、步长 50（早期） | 48.9% | corr 0.153 | MAPE 10.97% | 朴素惯性 47.7%；预测 \|收益\| 9.33% vs 实际 5.47%（**过度放大波动**） |

### 4.2 不影响最终结果 / 口径澄清与已证伪质疑（7 类）

| 类别 | 结论 | 依据 |
|---|---|---|
| **tokenizer 因果性质疑** | **不成立**。扰动末位，前 19 步 s1/s2 indices 完全相同、重构最大差 **0.0**，仅末位变化 5.179；量化层 `F.normalize` 沿特征维、`quantize()` 逐元素，无跨时间统计 | `[NUM]` `model/module.py:349` |
| **「训练时 5% Dropout」误读** | 论文里两处 5% 都与 dropout 无关：Appendix B（line 1252-1254）是**训练阶段对 5% 输入样本把 volume/amount 置零**的鲁棒性正则；Table 5（line 1407-1411）中 `0.05` 是 **Weight Decay**。Kronos-base 的 FFN/Residual Dropout 为 **0.20/0.20**，与本地 `config.json` 精确一致 | `[PAPER]` |
| **推理时 dropout** | 论文全文 "dropout" 仅出现 2 次，均在训练配置语境；Appendix C 的 Inference Hyperparameters 只讲 T 与 top-p。按 PyTorch 惯例由 `.eval()` 关闭，仓库内官方评估入口均显式 `.eval()`，可判定作者意图 | `[PAPER][CODE]` |
| **无 volume/amount 输入** | 官方研究人员说法**成立**。Appendix B（line 1248-1256）说明缺值时补 0 并有 5% 置零正则；Appendix D（line 1583-1587）说明 Crypto/Forex 评估**故意只用 OHLC**。实测：完整 6 列 vs 仅 OHLC 的 close 预测均值差 **0.0345 元 / 0.307%**，价格通道不是「瞎预测」；volume/amount 输出恒为 0，应忽略 | `[PAPER][NUM]` `examples/prediction_wo_vol_example.py` |
| 日历特征 | 未来日期的 `weekday/day/month` 是外生已知信息，不构成未来函数 | `[CODE][INFER]` |
| 论文主表格评估实现 | 预训练脚本、语料清洗、IC/RankIC 主表格生成代码**均未开源**，故对论文数字本身不作「有泄漏」断言，也不作「完全干净」断言 | `[CODE][PAPER]` 边界声明 |
| 语料基准污染风险 | 120 亿条 K 线覆盖 45 个交易所、预训练截止 2024-06、测试期自 2024-07；本地权重为后续发布版本，语料截止是否后移无可核验信息。属「不可从静态代码判定」，**仅列保留怀疑，不作结论** | `[PAPER]` 边界声明 |

---

## 5. 与本地修复副本的关系（重要）

本报告**描述的是官方原版仓库的状态**。审计过程中另有一份本地副本 `finmodel/`（同一官方仓库 + 本地权重 + 数据），曾做过以下修改，**这些修改不代表官方仓库已修复**：

| 修改 | 涉及本报告条目 |
|---|---|
| `KronosPredictor` 构造时补 `.eval()` | B1、B2（同源） |
| 移除 `top_k` 分支提前 `return`，使 `top_p` 生效 | B4 |
| 仅当 `amount` 确实缺失才估算，保留真实 `amount` | B5 |
| `calc_time_stamps` 支持 `pd.DatetimeIndex` | 3.2 崩溃型 API |
| `module.py` 的 `key_padding_mask` 改为 bool mask / `masked_fill` | 3.2 未触发缺陷① |
| `finetune_csv` 归一化统计量改为仅用历史 context | **B6 未来函数** |
| `finetune/qlib_test.py` 让 Dataset 返回 μ/σ 并在推理时反归一化 | B7 |
| WebUI 安全加固（默认 `debug=False` / `127.0.0.1`、路径白名单、CORS 收敛、JSON 容错） | 3.2 安全类 |
| 删除 `examples/`、根 `prediction_example.py`、`finetune_csv/examples/` | 第 ① 块（示例层，按需求整体移除，不逐条修） |

`finetune/dataset.py` 与 `finetune/train_predictor.py` 本就采用 context-only 因果归一化，**未改动**。已训练好的模型权重全程未触碰。

> 第 ③ 块（模型本身）**未做任何修改，也无法通过修改消除**。

---

## 6. 复现方法与环境

**环境**：Python 3.11 / `torch 2.5.1+cpu` / `numpy 1.26.4` / `pandas 2.2.2` / `huggingface_hub 0.33.1` / `matplotlib 3.9.3`；全程 `HF_HUB_OFFLINE=1`，权重与分词器由本地目录 `from_pretrained` 加载，无网络连接。

**权重**：本地 `model.safetensors` = **Kronos-base**，12 层 / `d_model 832` / `d_ff 2048` / 16 heads / 20-bit vocab / **102.3M 参数**，与论文 Table 1 逐项吻合；`tokenizer/config.json` 固定 `d_in=6`。

**数据**：`000001.SZ`（平安银行）日线 2628 行，2016-01 → 2026-10，字段 `open/high/low/close/volume/amount/timestamps`。

**回测协议**：严格 walk-forward —— 每个切点用截至前一日的 400 日窗口预测**次日**收盘，再把实际次日喂入、推进到下一时点；不使用随机切分，不引入未来信息。步长 25 交易日 → 89~90 个历史切点。

**可复核探针**：数值结论均有实测支撑；因果性、training/eval 差异、padding mask 等用轻量前向探针（CPU 数秒）验证；归一化泄漏幅度用纯 pandas/numpy 数值验证，不依赖模型推理。

---

## 7. 边界声明与免责

1. 本报告以**官方公开仓库静态审读**为主，辅以轻量数值探针与完整离线回测；未运行论文主表格的评估流程，未进行任何模型训练或微调，未连接 Hugging Face。
2. 论文主表格评估实现、预训练语料构成、权重版本历史**不在本仓库内**，因此本文**不对论文报告的数字本身作「有泄漏」或「造假」的断言**，仅列明无法核验之处。文中「伪造」一词仅用于描述示例脚本用随机数冒充模型输出这一**可由代码直接证明的实现行为**（A5），不指向论文数据。
3. 「未来函数」结论分三档：**确凿**（B6，代码可证）、**条件成立**（B8 + A1，取决于调用方数据）、**不成立**（官方核心路径与 tokenizer 因果性，见 3.3 / 4.2）。
4. 第 ③ 块的结论基于**单一标的（000001.SZ）、单一市场、日线、次日 horizon** 的离线实测。它支持「在该设定下未观察到稳定方向信号」，**不构成**对其它资产类别、其它 horizon、或论文所报 RankIC 口径的否定。扩大样本后结论可能变化。
5. 全部条目附官方原版 `文件:行号`，可逐项复核。行号基于 2026-11-19 下载的 `master` ZIP 快照；若上游仓库更新，行号可能漂移。

---

## 附录 A：证据索引（按文件）

| 文件 | 涉及条目 |
|---|---|
| `model/kronos.py` | B1(505-506), B2(310-328), B3(544,629), B4(352), B5(529-530,606-607), B8(519-547), B11(519,562), 3.2 崩溃型(472-479) |
| `model/module.py` | B1(354,398), B2(387,393,452-461), 3.2 潜在缺陷①(339-343,381-382), ②(109-129), 3.3 排除(349) |
| `finetune/dataset.py` | 3.3 排除(107-117) |
| `finetune/qlib_test.py` | B7(85-89,267-281), 3.2 盲区(211-212) |
| `finetune/train_predictor.py` | 3.3 排除(104-105,135) |
| `finetune/config.py` | B3(21) |
| `finetune/qlib_data_preprocess.py` | B9(22) |
| `finetune_csv/finetune_base_model.py` | **B6(33,118-127 / 核心 125,185,197)**, B9(40) |
| `finetune_csv/finetune_tokenizer.py` | B6(20,97,109) |
| `finetune_csv/train_sequential.py` | B6(15) |
| `examples/prediction_new.py` | A1(1198,1199,1229,1243), A2(559,560,720,734,745,757-823), A6(128-183), A8(38), A9(128) |
| `examples/prediction_new_GUI.py` | A1(1203,1204,1236,1258,1273), A2(854,1340,1353,1357,1369-1421), A3(1016-1017), A4(1031-1032), A6(430-485), A7(1098,1131), A8(340,398), A9(430) |
| `examples/prediction_akshare_2024-2025.py` | A1(427,428,465) |
| `examples/prediction_cn_markets_day.py` | A9(115) |
| `examples/get_date_new.py` | A6(398-489), A8(200), A9(398) |
| `examples/get_akshare_date_2024-2025_x.py` | A6(393-485), A8(216), A9(393) |
| `examples/yuce/historical_backtest.py` | A5(57-118, 98, 112) |
| `examples/prediction_example.py` | 2.3 正确写法对照(55) |
| `examples/prediction_wo_vol_example.py` | 4.2 口径澄清(10-20,43) |
| `webui/app.py` | 3.2 安全(25,78-84,345-346,708), B10(454-455,468-469) |
| `webui/run.py` | 3.2 安全(82) |
| `tests/test_kronos_regression.py` | 3.2 盲区(64-65,100-101) |
| `README.md` | 2.2 文档(206,211,214) |

---

*报告生成于 2026-11-19 · 行号基准：官方 `Kronos-master` ZIP 快照 · 全部实测离线完成*
