"""Draw real networks with node area and color encoding degree (PNG only)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx

from single_metric_experiment import make_cases, target_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', default='karate')
    args = parser.parse_args()
    output = Path('experiment_results/pvalue_comparison')
    output.mkdir(parents=True, exist_ok=True)
    for suite, name in [('real', args.graph)]:
        case = next(c for c in make_cases(suite) if c.name == name)
        network, labels = target_data(case)
        graph = nx.Graph()
        graph.add_nodes_from(range(network.n))
        graph.add_edges_from(network.edges)
        assert graph.number_of_nodes() == network.n and graph.number_of_edges() == network.m
        positions = nx.spring_layout(graph, seed=42, iterations=200)
        fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
        nodes = list(graph)
        degrees = [graph.degree(node) for node in nodes]
        nx.draw_networkx_edges(graph, positions, ax=ax, edge_color='#a8b3c4',
                               alpha=.7, width=.9)
        collection = nx.draw_networkx_nodes(
            graph, positions, nodelist=nodes, ax=ax,
            node_color=degrees, cmap=plt.cm.viridis,
            vmin=min(degrees), vmax=max(degrees),
            node_size=[32 + 208*(d-min(degrees))/max(1,max(degrees)-min(degrees)) for d in degrees],
            edgecolors='white', linewidths=.5)
        colorbar = fig.colorbar(collection, ax=ax, shrink=.65, pad=.02)
        colorbar.set_label('Degree')
        colorbar.set_ticks(sorted(set([min(degrees), *[round(max(degrees)*fraction) for fraction in (.25,.5,.75)], max(degrees)])))
        ax.set_title(f'{name}: N = {network.n}, M = {network.m}\n'
                     'Node size and color represent degree', fontsize=14)
        ax.margins(.1)
        ax.axis('off')
        path = output / f'{name}_network.png'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(path)


if __name__ == '__main__':
    main()
