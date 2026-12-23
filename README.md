# 节点中心性显著性检验

用随机网络作为参照，分别检验每个节点的 DC、PR、BC、CC 和 GPG 是否显著偏高。

## 运行实验

在项目根目录执行以下命令。真实网络的边列表放在 `network/*.txt`。

```powershell
python -m pip install igraph numpy scipy pandas networkx matplotlib
python single_metric_experiment.py --suite all --workers 4
```

将 `all` 换成 `benchmark`、`strength` 或 `real`，可分别运行模拟图基准实验、中心节点强度实验或真实网络实验。

默认对每张网络分别使用 GNM、配置模型和 Chung–Lu 模型，每种生成 500 张随机图。按指标计算右尾经验 p 值，Bonferroni 校正后 p < 0.01 判为显著。

## 查看结果

结果按实验类型保存在 `experiment_results/single_metric_a500_v1/` 下。先看 `report.md`，再查 `node_results.csv`（逐节点）、`graph_summary.csv`（逐图）或 `aggregate_summary.csv`（分组汇总）。使用相同参数重新运行可从检查点继续。

## 其他入口

扩展实验在 `experiment_support/` 下，例如 `python -m experiment_support.strength --hubs 4`。同目录的 `celegans`、`yeast` 和 `compare_null_models` 分别用于线虫、酵母和零模型对比。

本地绘图脚本放在 `plot/`，例如 `python -m plot.network_examples`。该目录不提交到 Git，缺少它时仍可运行实验并生成数据表。
