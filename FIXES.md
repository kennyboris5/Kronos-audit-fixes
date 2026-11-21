# Kronos 审计报告与修复版本 / Audit & Fixes

> 本仓库是 [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) 的一份**第三方审计与修复快照**，
> 与上游作者无隶属关系。上游代码按 MIT License 原样保留，版权归原作者所有。
> 本仓库**不修改任何已公开的预训练权重**，只修正推理、微调、示例与 WebUI 中的代码问题。
>
> This is an **unofficial third-party audit and fix snapshot** of shiyu-coder/Kronos.
> Pretrained weights are unchanged. No affiliation with the upstream authors.

完整审计（按「示例层 / 代码本身 / 模型本身」×「影响最终结果 / 不影响最终结果」分类）：
[docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) · [docs/AUDIT_REPORT.html](docs/AUDIT_REPORT.html)

---

## 1. 本次改动

- **改动文件：16 个**（14 个修改、2 个新增），官方原版作为第一个提交，全部修复作为第二个提交，`git show HEAD` 即为完整补丁。
- 分类统计：**影响最终结果 26 项**（示例层 9、代码本身 11、模型本身 6），**不影响最终结果 17 类**。
- **重要**：已训练好的权重没有改变；本仓库只修代码。权重层面的架构问题（如上下文长度、tokenizer 表达能力）不会因这些补丁而消失。

### 1.1 核心模型与推理（`model/kronos.py`, `model/module.py`）

| # | 问题 | 修复 |
|---|------|------|
| 1 | `KronosPredictor.__init__` 未调用 `.eval()`，权重新建后默认 `training=True`，推理时 dropout 仍然开启 | 对 tokenizer 和 model 显式 `.eval()` |
| 2 | `top_k_top_p_filtering` 中 `top_k>0` 时提前 `return`，导致 `top_p` 完全失效 | 去掉提前 return，两个过滤器串行生效 |
| 3 | 交叉注意力在 `q_len=1, k_len=L` 单步解码时仍套 `is_causal=True`，只看到首个 key | 改为 `self.training and q_len == seq_len` |
| 4 | `key_padding_mask` 直接加到 attention score 上，padding 位置没有被真正屏蔽 | 改为 additive mask，`torch.finfo(dtype).min` 填充 |
| 5 | `soft_entropy=False` 时 `avg_prob` 未初始化即被 metrics 引用 | 初始化 `avg_prob = None` |
| 6 | `temperature<=0` 未校验，产生 `nan` logits | 直接抛 `ValueError` |
| 7 | 缺 `volume` 时把**真实 `amount` 也清零**，抹掉有效信息 | 只补缺失列，不覆盖已有列 |
| 8 | `calc_time_stamps` 不接受文档承诺的 `pd.DatetimeIndex` | 统一归一化任意时间输入 |
| 9 | `df` 超过 `max_context` 时 μ/σ 在超长窗口上计算，与模型实际看到的窗口不一致 | `_align_context()` 截取最近 `max_context` 行后再归一化 |
| 10 | 历史段与预测段时间重叠时，Z-score 会吃到未来信息且不报错 | `_check_history_boundary()` 直接拒绝 |
| 11 | `y_timestamp` 长度与 `pred_len` 不符时静默错位 | 显式校验长度 |
| 12 | `predict_batch` 与 `predict` 的预处理逻辑重复且行为不一致 | 共用 `_prepare_frame` / `_align_context` / `_check_history_boundary` |

### 1.2 微调 / 数据集（`finetune_csv/finetune_base_model.py`, `finetune/qlib_test.py`）

- **确凿的未来函数**：`CustomKlineDataset.__getitem__` 在 `window = lookback + predict + 1` 的全窗口上算 μ/σ，把待预测区间的价格和波动水平泄进归一化统计量；验证集由同一类构造，因此 val loss 和 best checkpoint 也被污染。改为**只用 `x[:lookback]`** 计算。
- CSV 列名/列序校验，避免 tokenizer `d_in=6` 与 `close` 索引错位时静默训练。
- `qlib_test.py` 原本在 z-space 里算 `pred_close - last_close`，量纲随个股波动率变化，横截面 RankIC 无意义；现在返回 μ/σ，反归一化后用论文式 (11) `r_hat = p_hat_{t+H}/p_t - 1` 计算真实收益率。
- `feature_list` 长度/内容校验；`close_idx` 从配置中查找，不再硬编码 `3`。

### 1.3 示例层（`examples/`）

- `df.loc[-N:]` 在默认整数标签下取不到数据 → 改为 `df.iloc[-N:]`。
- 5 处 `pd.bdate_range` 用工作日冒充交易日 → 新增 `examples/trade_calendar.py`，用真实交易日历。
- 真实行情失败时静默生成随机游走冒充数据 → `ALLOW_SYNTHETIC_FALLBACK = False`，默认直接报错。
- `adjust="qfq"` 前复权改变预训练时的原始价格分布 → 改为 `adjust=""`。
- 主观「市场/行业/宏观 adjustment_factor」（0.85–1.15）会覆盖模型输出 → `ENABLE_MARKET_ADJUSTMENT = False`。
- GUI 示例中事后平滑重写预测轨迹 → `ENABLE_PREDICTION_SMOOTHING = False`。
- `yuce/historical_backtest.py` 原来调用随机游走占位函数冒充「模型回测」→ 改为真实调用 `KronosPredictor`，缺模型时明确失败。
- 修复链式赋值、导入路径等问题。

### 1.4 WebUI（`webui/app.py`, `webui/run.py`）

安全修复（保留全部功能）：

- `/api/load-data`、`/api/predict` 把客户端路径直接交给 `pd.read_csv` → `_safe_data_path()` 限制在数据目录内，拒绝路径穿越与任意文件读取。
- `debug=True` + `host=0.0.0.0` 把 Werkzeug 调试器（可 RCE）暴露到全网 → 默认 `127.0.0.1`、`debug=False`，需环境变量显式开启。
- `CORS(app)` 全放行 → 默认只允许本机同源，白名单可由 `KRONOS_WEBUI_CORS_ORIGINS` 配置。
- `request.get_json()` 缺 body 时抛 500 → `silent=True` 并校验 JSON 对象。

语义修复：

- 「最新数据」模式实际取文件**最前面**的 `lookback` 行 → 改为以文件末尾为锚点，取最后 `pred_len` 行作 target，其前 `lookback` 行作输入；图表起始索引与实际数据同步。

### 1.5 测试

- `tests/test_inference_utils.py`（新增）：eval 状态、单步非因果、top_p 生效、窗口截断、重叠拒绝、DatetimeIndex、缺失 amount 保留、默认 `T=0.6`。
- `tests/test_kronos_regression.py`：补 `.eval()` 断言。

---

## 2. 行为变更（升级前请阅读）

| 变更 | 原行为 | 现行为 | 如何恢复旧行为 |
|------|--------|--------|----------------|
| `predict` / `predict_batch` 默认温度 | `T=1.0` | `T=0.6`（论文 Table 6） | 显式传 `T=1.0` |
| 超长历史 | 用全量历史计算 μ/σ | 仅用最近 `max_context`（512）行 | 无；这是正确性修复 |
| 历史与预测时间重叠 | 静默产生未来函数 | 抛 `ValueError` | 无；这是正确性修复 |
| 示例数据获取失败 | 静默用随机游走 | 抛 `RuntimeError` | 设 `ALLOW_SYNTHETIC_FALLBACK=True`（仅界面冒烟测试） |
| WebUI 监听地址 | `0.0.0.0` + debug | `127.0.0.1` + 非 debug | 设 `KRONOS_WEBUI_HOST` / `KRONOS_WEBUI_DEBUG=1` |
| `qfq` / 主观调整 / 平滑 | 默认开启 | 默认关闭 | 见各示例顶部的开关常量 |

论文推理配置记录在 `KronosPredictor.PAPER_INFERENCE_CONFIG = {T: 0.6, top_p: 0.90, sample_count: 10}`。

---

## 3. 验证

- 全部 Python 文件 `py_compile` 通过。
- 运行时断言 **16/16 通过**：eval 状态、单步非因果注意力、top_p 生效、窗口截 512、重叠拒绝、真实 `amount≈1.27e9` 保留、`DatetimeIndex` 支持、默认 `T=0.6`、4 个新单测。
- 篡改输入历史**未来段**后，历史 90 步的归一化结果不变（无未来函数）。
- WebUI 4 类路径穿越用例全部 `REJECT`。

### 3.1 关于模型效果的独立回测（000001.SZ，纯离线）

在已修复的代码上，对次日（h=1）做 90 个滚动切点、真实推理：

- 方向准确率 **44.9%–46.7%**，贴近随机地板；
- RankIC **−0.06 ~ −0.11**，为负；
- 动量朴素基线 **53.3% / RankIC +0.177**，明显优于模型；
- 多样本集成 **N=10/15/20/25/30 均无正面效果**，N=30 反而更差。论文中「多次采样取均值提高 RankIC」在次日单步任务上未能复现。

结论：这些补丁修的是**代码正确性与可复现性**，不会把权重层面的能力缺陷变成 alpha。模型在次日方向预测上目前不具备可用信号。

---

## 4. 文件清单

```
model/kronos.py                                  model/module.py
finetune/qlib_test.py                            finetune_csv/finetune_base_model.py
examples/get_akshare_date_2024-2025_x.py         examples/get_date_new.py
examples/prediction_akshare_2024-2025.py         examples/prediction_cn_markets_day.py
examples/prediction_new.py                       examples/prediction_new_GUI.py
examples/trade_calendar.py            (新增)
examples/yuce/historical_backtest.py
tests/test_inference_utils.py         (新增)
tests/test_kronos_regression.py
webui/app.py                                     webui/run.py
docs/AUDIT_REPORT.md                             docs/AUDIT_REPORT.html
```

完整逐行 diff：`docs/kronos-fixes.patch`

---

## 5. 许可与声明

- 上游代码 © 2025 ShiYu，MIT License，见 [LICENSE](LICENSE)。本仓库保留原版权声明。
- 审计报告与修复注释按同样 MIT 条款提供。
- **不构成投资建议**。Kronos 是研究型模型，上游 README 亦声明其示例不适用于生产交易。
