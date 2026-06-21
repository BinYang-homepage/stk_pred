# QuantLab3 脚本使用说明

## 当前在用脚本（端到端选股 v2 主链路）

| 脚本 | 功能 |
| --- | --- |
| `run_experiment_e2e_modified_v2.py` | 滚动窗口训练 + 回测评估（不保存模型，用于评估与调参） |
| `run_predict_e2e_modified_v2.py` | 训练并保存一个模型，随后做未来选股预测 |
| `default_e2e.yaml` | 上述两个脚本共用的配置文件 |

两个脚本的「特征列 / 特征构建 / 标签 / 分类分桶 / 切窗」逻辑统一来自共享模块
`src/quantlab/pipeline/e2e.py`（单一事实来源），训练与预测口径保持一致。

### 运行实验（训练 + 回测评估）

```bash
cd E:/PythonWork/quantlab3
python scripts/run_experiment_e2e_modified_v2.py --cfg scripts/default_e2e.yaml
```

### 运行预测（训练并保存模型 + 选股）

```bash
cd E:/PythonWork/quantlab3
python scripts/run_predict_e2e_modified_v2.py --config scripts/default_e2e.yaml
# 已有模型时跳过训练直接预测：
python scripts/run_predict_e2e_modified_v2.py --config scripts/default_e2e.yaml --predict-only
# 忽略已有 checkpoint 强制重训：
python scripts/run_predict_e2e_modified_v2.py --config scripts/default_e2e.yaml --force-train
```

## 辅助/基础设施脚本

| 脚本 | 功能 |
| --- | --- |
| `setup_path.py` | 自动把 `src/` 加入 `sys.path`，供其它脚本 `import setup_path` |
| `ensure_conda_env.py` | 确保在目标 conda 环境中运行（必要时自动重启进程） |
| `enhanced_backtest.py` | 回测过滤分析的可选增强（实验脚本按需导入） |

## legacy/ 归档目录

`scripts/legacy/` 存放历史/实验/一次性脚本（早期版本 `run_experiment_e2e*`、
`run_predict_e2e_{fixed,smart,...}`、`replot_from_val*`、`compare_*`、`rerun_*`、
`test_*`、`debug_*` 及其相关文档/配置）。这些脚本**不属于当前主链路**，仅作参考留存，
可能依赖已变更的接口，不保证可直接运行。

## 配置要点（`default_e2e.yaml`）

- `train.portfolio_tau`：soft top-k 温度，使 portfolio 损失对模型可微（产生有效梯度）的关键超参，建议 0.1~1.0 调。
- `train.patience`：>0 即启用早停（含前 3 轮预热，且仅当 Val-Portfolio<0 后才计数）；设为 0 跑满所有 epochs。
- `predict.force_train`：true=每次预测前先训练；false=复用已存模型。
- `predict.force_redownload`：true=预测阶段强制重新下载行情；false=复用本地缓存面板。

## 注意事项

1. **工作目录**：在项目根目录 `quantlab3/` 下运行脚本。
2. **Python 版本**：需要 Python >= 3.9。
3. **依赖安装**：确保已安装 `pyproject.toml` 中列出的依赖。
4. **数据路径**：确保 `data/` 目录下有相应数据文件，或在配置中正确设置 `paths.data_dir`。
