# GenSO

[English](README.md) · [论文](https://papers.ssrn.com/abstract=7127438)

GenSO 用大语言模型生成非线性基函数，通过 [LPBS_v2](GenSO/methods/LPBS_v2) 搜索决策规则的表示形式。演化搜索基于香港城市大学 MetaAI 团队的 EoH。

| 问题 | 源码 | 基准方法 | 实验归档 |
| --- | --- | --- | --- |
| 多阶段库存控制 | [MSIC](GenSO/problems/msic) | [示例](MSIC-demo) | [主实验及扩展实验](Experiment-Results/MSIC/readme.md) |
| 数据中心选址与调度 | [DataCenter](GenSO/problems/dc) | [示例](DataCenter-demo) | [两期与八期实验](Experiment-Results/DataCenter/readme.md) |

## 启动单次搜索

使用 Python 3.10 及以上版本，并配置能求解对应规模模型的 Gurobi 许可证。搜索前设置环境变量 DEEPSEEK_API_KEY。模型调用会产生费用，请在隔离环境中运行生成的 Python 代码。绘制地图需另装 Cartopy。

    python -m pip install -e .
    python -m GenSO.run --problem msic --runs 1
    python -m GenSO.run --problem dc --runs 1

新结果默认写入 GenSO/out，可用 --output 指定目录。归档中的 MSIC 和 DataCenter 主实验分别使用 20 和 15 的种群规模，均演化 10 代。DataCenter 各周期的 run_01 为预实验。具体参数见归档说明和批处理脚本。批处理会写入实验目录，建议另用副本运行。

## 核验库存结果

以下命令检查基准记录并复算 160 次实验的库存成本，输出应为 160 和 32。核验会执行归档中的 Python 函数，请只使用可信副本。

    python -c "from GenSO.problems.msic.finalize import collect, summary; data, runs = collect(); print(len(runs), len(summary(data)))"
