# Significance Testing for Node Centrality

This project tests whether a node’s centrality is unusually high compared with nodes in random graphs. It evaluates degree centrality (DC), PageRank (PR), betweenness centrality (BC), closeness centrality (CC), and geometric potential gain (GPG) separately.

## Run the experiments

Place real-network edge lists in `network/` as `.txt` files. Run these commands from the project root.

```powershell
python -m pip install igraph numpy scipy pandas networkx matplotlib
python single_metric_experiment.py --suite all --workers 4
```

To run a single suite, replace `all` with `benchmark` for synthetic benchmarks, `strength` for experiments that vary hub strength, or `real` for real networks.

For each input network, the default settings generate 500 random graphs per null model (G(n, m), configuration, and Chung–Lu). Each measure uses an upper-tail empirical p-value. A node is significant if its Bonferroni-adjusted p-value is below 0.01.

## View results

Each suite has its own folder under `experiment_results/single_metric_a500_v1/`. Start with `report.md`. For details, see `node_results.csv` for individual nodes, `graph_summary.csv` for each graph, and `aggregate_summary.csv` for group summaries. Rerun the same command to resume from checkpoints.

## Additional experiments and plots

Run additional experiments as modules from the project root, for example `python -m experiment_support.strength --hubs 4`. The `experiment_support/` package also includes `celegans` for the *C. elegans* connectome, `yeast` for yeast essentiality, and `compare_null_models` for null model comparisons.

Git excludes the local `plot/` directory. Experiments and data exports work without it. If you have the plotting scripts locally, try `python -m plot.network_examples`.
