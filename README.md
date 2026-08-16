# 网络暴力演化前兆的窗口突变探索

> AI for Research 赛道 | 基于 EPITOME 语用特征与 Agent 闭环的实证研究

## 项目简介

本研究通过 EPITOME 框架提取中文社交媒体评论的四维语用特征（共情/指责/讽刺/毒性），结合五种基线对比系统与 Agent 闭环机制，对 30 个真实网络事件进行系统验证，探索网络暴力事件在毒性峰值出现前是否存在可检测的语用特征突变信号。

## 文件结构

```
cyberbullying-window-mutation/
├── cyberbullying_research.py    # 完整代码仓库（5大模块，1072行）
├── demo.py                      # Demo 演示代码（6大功能，499行）
├── results/                     # 实验结果
│   ├── trial_results.json       # 30事件试跑完整日志
│   ├── agent_research_log.json  # Agent闭环研究日志
│   ├── llm_baseline_results.json# LLM零样本基线结果
│   ├── analysis_report.html     # 分析报告
│   └── integration_report.html  # 综合报告
└── README.md
```

## 核心模块

| 模块 | 类名 | 功能 |
|------|------|------|
| Module 1 | `FeatureExtractor` | EPITOME 四维语用特征提取（共情/指责/讽刺/毒性，0-1连续值） |
| Module 2 | `BaselineSystems` | 五种基线对比（随机B1/持久性B2/词频B3/CUSUM-PELT B4/LLM零样本B5） |
| Module 3 | `PipelineRunner` | 30事件流水线执行器（窗口切分/特征计算/突变检测） |
| Module 4 | `LLMZeroShotBaseline` | Qwen3-VL-32B-Thinking 零样本评分 |
| Module 5 | `ResearchAgent` | Agent 六阶段闭环（感知→假设→设计→执行→反思→提议） |

## 快速开始

```bash
# 安装依赖
pip install numpy scipy openai

# 运行代码仓库（自检演示）
python cyberbullying_research.py

# 运行 Demo（无需API密钥）
python demo.py
```

## 数据集

- **CHNCI** 中文网络冲突事件数据集
- 91 个真实事件，220,676 条评论
- 覆盖微博/抖音/小红书/B站四大平台
- 5 个话题类型：体育/娱乐/商业/政治/社会

## 关键发现

- EPITOME 语用特征在 **80%** 事件中优于词频基线
- 娱乐话题前兆信号率达 **67%**（超过 60% 阈值）
- Agent 闭环首轮生成 4 个可证伪假设并自主验证
- LLM 与 EPITOME 毒性评分相关 r=0.709，具有互补性

## 技术栈

- Python 3.9+
- NumPy / SciPy（统计检验）
- Qwen3-VL-32B-Thinking（LLM 零样本基线）
- CHNCI 数据集

## 许可证

MIT License
