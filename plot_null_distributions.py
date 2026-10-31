"""Plot pooled-node null centrality distributions for simulated or real networks."""
import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from single_metric_experiment import Case, MODELS, edge_digest, make_cases, target_data, null_edges, upper_tail_p
from experiment_support.network_core import Network
from experiment_support.centrality import compute_multiple_scores_igraph

METRICS = ['degree', 'pagerank', 'betweenness', 'closeness', 'gpg']
LABELS = ['DC', 'PageRank', 'BC', 'CC', 'GPG']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', default='dolphins')
    parser.add_argument('--suite', choices=['real', 'benchmark', 'strength'], default='real')
    parser.add_argument('--reuse-scores', action='store_true', help='Reuse previously saved reference scores after checking provenance')
    parser.add_argument('--connectome', action='store_true', help='Read a completed run_celegans_experiment output directory')
    parser.add_argument('--reference-graphs', type=int, default=500)
    parser.add_argument('--input-root', type=Path, default=Path('experiment_results/equal_weight_p_fusion_a500_b500_v3'))
    parser.add_argument('--output', type=Path, default=Path('experiment_results/pvalue_comparison'))
    args = parser.parse_args()
    if args.reference_graphs < 1:
        parser.error('reference-graphs must be positive')
    input_dir = args.input_root if args.connectome else args.input_root / args.suite
    existing = pd.read_csv(input_dir / 'node_results.csv', dtype={'node': str})
    settings = json.loads((input_dir / 'settings.json').read_text())
    if args.connectome:
        frame = existing[existing.null_model == 'gnm'].sort_values('node_index')
        neuron_labels = frame.node.tolist()
        mapping = {name:i for i,name in enumerate(neuron_labels)}
        edge_frame = pd.read_csv(input_dir/'target_edges.csv')
        edges = tuple((mapping[r.source],mapping[r.target]) for r in edge_frame.itertuples())
        hubs = frozenset(frame.loc[frame.literature_rich_club,'node_index'])
        network = Network(args.graph,len(frame),edges,hubs,len(edges),len(hubs),None,None)
        digest = edge_digest(network)
        if digest != settings['target_sha256']:
            raise ValueError('Connectome edge digest differs from experiment')
        cases = [Case('real',args.graph,'connectome','literature_annotated',model,settings['alpha'],
                      f'20261031:{args.graph}:{model}:{digest}',digest,network=network) for model in MODELS]
    else:
        cases = [c for c in make_cases(args.suite) if c.name == args.graph]
    if len(cases) != 3:
        parser.error('graph must identify one target in the selected suite')
    fig, axes = plt.subplots(3, 5, figsize=(18, 10), sharex='col', constrained_layout=True)
    all_arrays, records, provenance = {}, [], []
    cached = None
    if args.reuse_scores:
        metadata = json.loads((args.output/f'{args.graph}_null_settings.json').read_text())
        expected = [{'model':c.model, 'seed':c.reference_seed, 'source_sha256':c.target_sha256} for c in cases]
        if metadata['reference_graphs'] != args.reference_graphs or metadata['cases'] != expected:
            raise ValueError('Cached scores do not match requested experiment')
        cached = np.load(args.output/f'{args.graph}_null_scores.npz')
    for row, case in enumerate(cases):
        network, labels = target_data(case)
        rng = random.Random(case.reference_seed)
        offsets = [i * (2 * network.n - i - 1) // 2 for i in range(network.n)]
        observed = compute_multiple_scores_igraph(network.n, network.edges, METRICS)
        pooled = {m: [] for m in METRICS}
        if cached is not None:
            pooled = {m: cached[case.model+'_'+m].ravel() for m in METRICS}
        else:
            for _ in range(args.reference_graphs):
                scores = compute_multiple_scores_igraph(network.n, null_edges(case, network, rng, offsets), METRICS)
                for m in METRICS:
                    pooled[m].extend(scores[m])
        previous = existing[(existing.graph == case.name) & (existing.null_model == case.model)].set_index('node_index').loc[range(network.n)]
        provenance.append({'model':case.model, 'seed':case.reference_seed, 'source_sha256':case.target_sha256})
        for col, metric in enumerate(METRICS):
            values = np.asarray(pooled[metric])
            target = np.asarray(observed[metric])
            assert len(values) == network.n * args.reference_graphs and np.isfinite(values).all()
            if args.reference_graphs == settings['reference_graphs']:
                np.testing.assert_allclose(upper_tail_p(values,target), previous['p_'+metric], rtol=1e-10, atol=1e-14)
            all_arrays[case.model+'_'+metric] = values.reshape(args.reference_graphs,network.n)
            all_arrays['observed_'+metric] = target
            ax = axes[row,col]
            if metric == 'degree':
                bins = np.arange(min(values.min(),target.min())-.5, max(values.max(),target.max())+1.5)
            else:
                bins = np.linspace(min(values.min(),target.min()),max(values.max(),target.max()),51)
            ax.hist(values,bins=bins,density=True,color=f'C{col}',alpha=.55,label='Pooled null nodes')
            ax.hist(target,bins=bins,density=True,histtype='step',color='black',linewidth=1.2,label='Observed nodes')
            ax.plot(target,np.zeros_like(target),'|',color='black',alpha=.45,markersize=6)
            threshold = case.alpha / network.n
            # p(s)=(1+count(reference>=s))/(L+1); significance is strict.
            max_exceedances = int(np.ceil(threshold * (len(values)+1) - 1)) - 1
            critical = np.nan
            if max_exceedances >= 0:
                critical = np.sort(values)[len(values)-max_exceedances-1]
                np.testing.assert_array_equal(target > critical,
                                              upper_tail_p(values, target) < threshold)
                ax.axvline(critical, color='crimson', linestyle='--', linewidth=1.4,
                           label='Bonferroni score boundary')
            else:
                ax.text(.98, .95, 'Threshold below empirical resolution',
                        transform=ax.transAxes, ha='right', va='top', fontsize=7)
            if network.hubs:
                hub_indices = sorted(network.hubs)
                ax.scatter(target[hub_indices], np.full(len(hub_indices), .025),
                           transform=ax.get_xaxis_transform(), marker='*', s=45,
                           color='#ffbf00', edgecolors='black', linewidths=.5,
                           label='Literature rich-club neurons' if args.connectome else 'Planted hubs', zorder=5)
            ax.set(title=f'{case.model} / {LABELS[col]}',xlabel='Centrality score',ylabel='Probability density')
            ax.ticklabel_format(axis='x',style='sci',scilimits=(-3,4))
            records.append({'model':case.model,'metric':metric,'null_node_count':len(values),'mean':values.mean(),'std':values.std(),'q95':np.quantile(values,.95),'q99':np.quantile(values,.99),'max':values.max(),'raw_p_threshold':threshold,'score_boundary_strict':critical})
        print(case.model,'complete',flush=True)
    axes[0,0].legend(fontsize=8)
    hub_caption = 'literature rich-club neurons' if args.connectome else 'planted hubs'
    fig.suptitle(f'{args.graph}: pooled-node null centrality distributions\n{args.reference_graphs} null graphs/model; black = observed scores; red dashed = Bonferroni score boundary; stars = {hub_caption}; column x-scales shared')
    args.output.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output/f'{args.graph}_null_distributions.png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    if cached is not None:
        cached.close()
    np.savez_compressed(args.output/f'{args.graph}_null_scores.npz',**all_arrays)
    pd.DataFrame(records).to_csv(args.output/f'{args.graph}_null_summary.csv',index=False)
    (args.output/f'{args.graph}_null_settings.json').write_text(json.dumps({'reference_graphs':args.reference_graphs,'pooling':'all nodes in each null graph; dependent observations, not independent node samples','cases':provenance},indent=2))
    print('Saved:',args.output/f'{args.graph}_null_distributions.png')


if __name__ == '__main__':
    main()
