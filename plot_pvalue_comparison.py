"""Compare existing node p-values: python plot_pvalue_comparison.py."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ['degree', 'pagerank', 'betweenness', 'closeness', 'gpg']
LABELS = ['DC', 'PageRank', 'BC', 'CC', 'GPG']
MODELS = ['gnm', 'configuration', 'chung_lu']
SELECTION = {'benchmark': ['G1_rep01', 'G5_rep01'],
             'real': ['karate', 'dolphins', 'usair']}


def save(fig, output, name):
    fig.savefig(output / (name + '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('experiment_results/equal_weight_p_fusion_a500_b500_v3'))
    parser.add_argument('--output', type=Path, default=Path('experiment_results/pvalue_comparison'))
    parser.add_argument('--graph', help='Plot one real dataset from a flat input directory')
    parser.add_argument('--all-labels', action='store_true', help='Label every node in the full heatmap')
    args = parser.parse_args()
    frames, provenance = [], {}
    selection = {'real': [args.graph]} if args.graph else SELECTION
    for suite, names in selection.items():
        root = args.input_root if args.graph else args.input_root / suite
        settings = json.loads((root / 'settings.json').read_text(encoding='utf-8'))
        if settings['reference_graphs'] != 500:
            raise ValueError(f'{root}: expected 500 reference graphs')
        provenance[suite] = {k: v for k, v in settings.items() if k != 'cases'}
        frame = pd.read_csv(root / 'node_results.csv', dtype={'node': str})
        if 'literature_rich_club' in frame:
            frame['true_hub'] = frame.literature_rich_club
        frames.append(frame[frame.graph.isin(names)].copy())
    data = pd.concat(frames, ignore_index=True)
    # Validate all inputs before producing any artifacts.
    for suite, names in selection.items():
        for name in names:
            selected = data[(data.suite == suite) & (data.graph == name)]
            node_sets = []
            for model in MODELS:
                part = selected[selected.null_model == model]
                if part.empty or part.node_index.duplicated().any() or part.node.duplicated().any():
                    raise ValueError(f'{name}/{model}: missing or duplicate nodes')
                if part.N.nunique() != 1 or len(part) != int(part.N.iloc[0]):
                    raise ValueError(f'{name}/{model}: incorrect node count')
                values = part[['p_' + m for m in METRICS]].to_numpy(float)
                if not (np.isfinite(values).all() and (values > 0).all() and (values <= 1).all()):
                    raise ValueError(f'{name}/{model}: invalid p-values')
                node_sets.append(set(zip(part.node_index, part.node, part.true_hub.fillna(''))))
            if any(nodes != node_sets[0] for nodes in node_sets):
                raise ValueError(f'{name}: inconsistent node identities or hub labels')
            hubs = selected[selected.null_model == MODELS[0]].true_hub.fillna(False).astype(bool).sum()
            if suite == 'benchmark' and hubs != (5 if name == 'G5_rep01' else 0):
                raise ValueError(f'{name}: incorrect hub labels')
    args.output.mkdir(parents=True, exist_ok=True)
    long_rows, orders, correlations, summaries, observations = [], [], [], [], []
    plt.rcParams.update({'font.size': 9})
    for name, group in data.groupby('graph', sort=False):
        rank_rows = []
        for model in MODELS:
            part = group[group.null_model == model].set_index('node_index')
            rank_rows.append(part[['p_' + m for m in METRICS]].rank(method='average').mean(axis=1))
        order = pd.concat(rank_rows, axis=1).mean(axis=1).rename('mean_rank').reset_index().sort_values(['mean_rank', 'node_index'])
        order['graph'] = name
        order['display_order'] = np.arange(len(order))
        orders.append(order)
        indices = order.node_index.tolist()
        n = len(indices)
        dist, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
        heat, heat_axes = plt.subplots(1, 3, figsize=(12, 7.5) if args.graph else (13, 9), constrained_layout=True)
        corrfig, corr_axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
        vmax = float(-np.log10(group[['p_' + m for m in METRICS]].min().min()))
        for row, model in enumerate(MODELS):
            part = group[group.null_model == model].set_index('node_index').loc[indices]
            p = part[['p_' + m for m in METRICS]].copy()
            p.columns = LABELS
            for j, metric in enumerate(METRICS):
                values = p.iloc[:, j].to_numpy()
                x = np.sort(values)
                y = np.arange(1, n + 1) / n
                for ax in axes[row]:
                    ax.step(np.r_[0, x], np.r_[0, y], where='post', label=LABELS[j], color=f'C{j}')
                for idx, record in part.iterrows():
                    long_rows.append(dict(graph=name, null_model=model, node=record.node, node_index=idx, true_hub=record.true_hub, metric=metric, p=record['p_' + metric], significant=record['p_' + metric] < .01/n))
                summaries.append(dict(graph=name, null_model=model, metric=metric, minimum=values.min(), q01=np.quantile(values,.01), q05=np.quantile(values,.05), median=np.median(values), significant_nodes=int((values < .01/n).sum())))
            for col, ax in enumerate(axes[row]):
                reference_x = np.geomspace(1e-8, 1, 300) if col else np.array([0., 1.])
                ax.plot(reference_x, reference_x, ':', color='gray', label='Uniform reference')
                ax.axvline(.01, color='gray', linestyle='--', label='p = 0.01')
                ax.axvline(.01/n, color='black', linestyle=':', label='p = 0.01/N')
                ax.set(title=model, xlabel='Raw p-value', ylabel='Fraction of nodes', ylim=(0,1))
                if col:
                    ax.set_xscale('log')
                    ax.set_xlim(min(float(p.min().min()), .01/n)*.7, .1)
                    ax.set_ylim(0, min(1., max(.1, float((p <= .1).mean().max()) * 1.1)))
                else:
                    ax.set_xlim(0,1)
            ax = heat_axes[row]
            im = ax.imshow(-np.log10(p.to_numpy()), aspect='auto', vmin=0, vmax=vmax, cmap='viridis')
            yy, xx = np.where(p.to_numpy() < .01/n)
            ax.scatter(xx, yy, s=9, marker='x', color='red', linewidths=.6)
            if args.graph and n > 70:
                # Keep every heatmap cell; label important rows and sparse reference rows.
                hub_ticks = [i for i in range(n) if pd.notna(part.iloc[i].true_hub) and bool(part.iloc[i].true_hub)]
                ticks = sorted(hub_ticks)
                for candidate in np.linspace(0, n-1, 14).astype(int):
                    if all(abs(candidate-t) >= 7 for t in ticks):
                        ticks.append(int(candidate))
                ticks = np.asarray(sorted(ticks))
            else:
                ticks = np.arange(n) if n <= 70 or args.all_labels else np.unique(np.linspace(0,n-1,25).astype(int))
            labels = [str(part.iloc[i].node) + (' *' if pd.notna(part.iloc[i].true_hub) and bool(part.iloc[i].true_hub) else '') for i in ticks]
            ax.set(xticks=range(5), xticklabels=LABELS, yticks=ticks, yticklabels=labels, title=model, ylabel='Node (* literature hub; red x significant)' if args.graph else 'Node (* planted hub; red x significant)')
            ax.tick_params(axis='y', labelsize=6)
            if args.graph:
                ax.set_yticks([])
                previous_label = -6.
                for tick, label in zip(ticks, labels):
                    label_y = max(float(tick), previous_label + 5.5)
                    previous_label = label_y
                    ax.annotate(label, xy=(-.5, tick), xycoords='data',
                                xytext=(-.08, label_y), textcoords=ax.get_yaxis_transform(),
                                ha='right', va='center', fontsize=6,
                                arrowprops=dict(arrowstyle='-', color='.55', lw=.4),
                                annotation_clip=False)
                ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, labelsize=8)
            c = p.corr(method='spearman')
            cm = corr_axes[row].imshow(c, vmin=-1, vmax=1, cmap='coolwarm')
            corr_axes[row].set(xticks=range(5), xticklabels=LABELS, yticks=range(5), yticklabels=LABELS, title=model)
            for i in range(5):
                for j in range(5):
                    value = c.iloc[i,j]
                    corr_axes[row].text(j,i, f'{value:.2f}' if pd.notna(value) else 'NA', ha='center', va='center', fontsize=8)
                    correlations.append(dict(graph=name,null_model=model,metric_a=METRICS[i],metric_b=METRICS[j],spearman=value))
            observations.append(f"- {name}, {model}: significant counts (DC/PR/BC/CC/GPG) = " + '/'.join(str(int((p.iloc[:,i] < .01/n).sum())) for i in range(5)))
        axes[0,0].legend(fontsize=7, loc='upper left')
        dist.suptitle(f'{name} (N={n}): raw p-value ECDF and lower tail')
        heat.suptitle(f'{name}: node comparison, shared ordering')
        heat.colorbar(im, ax=heat_axes, label='-log10(raw p)', fraction=.025, pad=.02, shrink=.75)
        corrfig.suptitle(f'{name}: Spearman correlation of node p-values')
        corrfig.colorbar(cm, ax=corr_axes, label='Spearman rho')
        save(dist,args.output,name+'_distribution')
        save(heat,args.output,name+'_nodes')
        save(corrfig,args.output,name+'_correlation')
    for filename, frame in [('node_pvalues',pd.DataFrame(long_rows)), ('node_order',pd.concat(orders)), ('correlations',pd.DataFrame(correlations)), ('summary',pd.DataFrame(summaries))]:
        frame.to_csv(args.output / (filename+'.csv'),index=False)
    (args.output/'provenance.json').write_text(json.dumps({'input_root':str(args.input_root.resolve()),'settings':provenance},indent=2),encoding='utf-8')
    report = ['# Centrality p-value comparison', '', 'Source: '+str(args.input_root.resolve()), '500 reference graphs per case; pooled-node upper-tail empirical p-values; ties count as exceedances.', 'Metrics: DC, PageRank, BC, CC, GPG. Models are displayed separately.', 'G1/G5: n=500, background p=0.01, respectively 0/5 planted hubs; distinct realizations, not a paired intervention.', 'Node ordering: average within-metric p-value rank across all metrics and models; ties by node_index.', 'Heatmap red x: raw p < 0.01/N. Color scales are shared within each dataset.', 'Correlation uses average ranks for ties; constant columns yield NA.', 'Uniform lines are visual references, not a calibration test. Correlation measures agreement, not accuracy.', 'Real data have no hub ground truth. These fixed single-realization examples do not establish performance across repetitions.', '', '## Observed significant node counts', *observations]
    if args.graph:
        report = [line for line in report if not line.startswith('G1/G5:')]
        report = [line.replace('Real data have no hub ground truth.',
                  'Literature rich-club annotations are an external comparison set, not complete binary ground truth.') for line in report]
        report.insert(5, 'Heatmap includes all nodes; * marks literature rich-club neurons.')
    (args.output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('Results:',args.output.resolve())


if __name__ == '__main__':
    main()
