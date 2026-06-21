# QuantLab3

一个基于 Transformer 的量化研究框架，用于超额收益 RankIC 预测和回测。

## 项目简介

QuantLab3 是一个类似 Qlib 风格的量化研究脚手架，专注于使用 Transformer 模型进行时序特征学习和超额收益预测。

## 项目结构

```
quantlab3/
├── src/
│   └── quantlab/          # 核心模块
│       ├── data/         # 数据加载和处理
│       ├── features/     # 特征工程
│       ├── labels/       # 标签生成
│       ├── preprocess/   # 数据预处理
│       ├── models/       # 模型定义
│       ├── training/     # 训练和推理
│       ├── backtest/     # 回测系统
│       ├── report/       # 报告生成
│       └── utils/        # 工具函数
├── scripts/              # 脚本目录
│   ├── run_experiment_e2e_modified_v2.py  # 端到端实验脚本
│   ├── run_predict_e2e_modified_v2.py     # 预测脚本
│   └── default_e2e.yaml                   # 配置文件
├── data/                 # 数据目录（不包含在git中）
├── models/               # 模型文件（不包含在git中）
├── results/              # 实验结果（不包含在git中）
└── pyproject.toml        # 项目配置
```

## 功能特性

- **数据加载**: 支持从 baostock 等数据源加载股票数据
- **特征工程**: 灵活的特征计算引擎
- **模型训练**: 基于 Transformer 的时序模型
- **回测系统**: 完整的回测框架，支持多种策略
- **报告生成**: 自动生成回测报告和可视化

## 环境要求

- Python >= 3.9
- 依赖包见 `pyproject.toml`

## 安装

```bash
# 克隆仓库
git clone <repository-url>
cd quantlab3

# 安装依赖
pip install -e .
```

## 使用方法

详细的使用说明请参考 [scripts/README.md](scripts/README.md)

### 运行实验

```bash
python scripts/run_experiment_e2e_modified_v2.py --config scripts/default_e2e.yaml
```

### 运行预测

```bash
python scripts/run_predict_e2e_modified_v2.py --config scripts/default_e2e.yaml
```

## 配置说明

主要配置文件为 `scripts/default_e2e.yaml`，包含：
- 数据路径配置
- 特征配置
- 模型参数
- 回测参数

## 注意事项

- 数据文件、模型文件和结果文件不包含在 git 仓库中（见 `.gitignore`）
- 确保在项目根目录下运行脚本
- 首次使用需要准备相应的数据文件

## 作者

Tim

## 许可证

[待定]



