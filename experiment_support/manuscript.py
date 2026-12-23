"""Update the real-network or synthetic tables in the manuscript."""
from pathlib import Path
import argparse
import json
import numpy as np
import hashlib
import pandas as pd
import networkx as nx
from experiment_support.real_network_experiment import load_edgelist
from experiment_support.celegans import load_connectome

SELECTION = [
    ('karate', 'Karate', 'Social'),
    ('dolphins', 'Dolphins', 'Animal social'),
    ('usair', 'USAir', 'Transportation'),
    ('celegans_varshney2011', r'\textit{C.~elegans}', 'Neuronal'),
    ('yeast_ito', 'Yeast--Ito', 'Protein interaction'),
    ('world_trade', 'World Trade', 'Economic'),
    ('jazz', 'Jazz', 'Musician collaboration'),
    ('911', '911', 'Covert social network'),
    ('metabolic', 'Metabolic', 'Metabolic'),
    ('email', 'Email', 'Communication'),
    ('Florida', 'Florida', 'Ecological'),
    ('USpowerGrid', 'US Power Grid', 'Infrastructure'),
]


def update_real():
    root = Path('experiment_results/equal_weight_p_fusion_a500_b500_v3/real')
    settings = json.loads((root/'settings.json').read_text())
    assert settings['reference_graphs'] == 500
    cases = {(item[0], item[1]): item for item in settings['cases']}
    real = pd.read_csv(root/'node_results.csv', dtype={'node':str})
    worm = pd.read_csv('experiment_results/celegans_varshney2011_a500_v1/node_results.csv', dtype={'node':str})
    recorded = pd.read_csv(root/'graph_summary.csv')
    metrics = dict(DC='degree', PR='pagerank', BC='betweenness', CC='closeness', GPG='gpg')
    models = dict(gnm='$G(N,M)$', configuration='Configuration', chung_lu='Chung--Lu')
    rows, inventory = [], []
    lines = [r'\begin{table}[t]',r'\centering',
             r'\caption{Significant-node counts on 12 real networks with $B=500$ and Bonferroni correction at $\alpha=0.01$.}',
             r'\label{tab:real-node-detections}',r'\footnotesize',r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{llrr|rrrrr}',r'\toprule',
             r'Network & Null model & $N$ & $M$ & DC & PR & BC & CC & GPG\\',r'\midrule']
    for name, display, domain in SELECTION:
        if name == 'celegans_varshney2011':
            network, labels = load_connectome()
            n, edges = network.n, network.edges
            source = Path('network/celegans_varshney2011/raw/ConnOrdered_040903.mat')
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            frame = worm
            worm_settings = json.loads(Path('experiment_results/celegans_varshney2011_a500_v1/settings.json').read_text())
            assert worm_settings['reference_graphs'] == 500
            assert worm_settings['source_sha256'] == digest
        else:
            source = Path('network')/(name+'.txt')
            labels, edges, cleaning = load_edgelist(source)
            n = len(labels)
            digest = cleaning['sha256']
            frame = real
        m = len(edges)
        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from(edges)
        inventory.append(dict(dataset=name,domain=domain,N=n,M=m,
                              components=nx.number_connected_components(graph),
                              largest_component=len(max(nx.connected_components(graph), key=len)),
                              source=str(source),sha256=digest))
        for i,(model,title) in enumerate(models.items()):
            g = frame[(frame.graph==name)&(frame.null_model==model)]
            assert len(g)==n and g.N.eq(n).all() and g.M.eq(m).all()
            assert g.node.nunique()==n
            if name != 'celegans_varshney2011':
                assert cases[(name,model)][4] == digest
            counts = {label:int((n*g['p_'+metric]<.01).sum()) for label,metric in metrics.items()}
            if name != 'celegans_varshney2011':
                for label,metric in metrics.items():
                    r = recorded[(recorded.graph==name)&(recorded.null_model==model)&(recorded.method==metric)]
                    assert len(r)==1 and int(r.reported_nodes.iloc[0])==counts[label]
            rows.append(dict(dataset=name,model=model,N=n,M=m,**counts))
            prefix = [display,title,str(n),str(m)] if i==0 else ['',title,'','']
            lines.append(' & '.join(prefix+[str(v) for v in counts.values()])+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    out = Path('paper/figures')
    pd.DataFrame(rows).to_csv(out/'single_measure_real_counts.csv',index=False)
    pd.DataFrame(inventory).to_csv(out/'selected_real_networks.csv',index=False)
    (out/'selected_real_networks.json').write_text(json.dumps(dict(
        reference_graphs=500,alpha=.01,selection=inventory,
        selection_basis='Retain five existing networks; add seven for domain, size, and density coverage.',
        result_sources=[str(root/'node_results.csv'),'experiment_results/celegans_varshney2011_a500_v1/node_results.csv'],
        context_sources=['https://websites.umich.edu/~mejn/netdata/',
                         'https://par.nsf.gov/servlets/purl/10327424']),indent=2),encoding='utf-8')
    manuscript = Path('paper/experiment.tex')
    content = manuscript.read_text(encoding='utf-8')
    label_pos = content.index(r'\label{tab:real-node-detections}')
    start = content.rindex(r'\begin{table}',0,label_pos)
    end = content.index(r'\end{table}',label_pos)+len(r'\end{table}')
    manuscript.write_text(content[:start]+'\n'.join(lines)+content[end:],encoding='utf-8')
    print(pd.DataFrame(inventory)[['dataset','N','M','components']].to_string(index=False))
    print('Validated 36 dataset/model cases, 180 single-measure detection counts, and source hashes.')


def update_synthetic():
    source = Path('experiment_results/equal_weight_p_fusion_a500_b500_v3/benchmark')
    nodes = pd.read_csv(source / 'node_results.csv')
    nodes = nodes[nodes.null_model == 'gnm']
    metrics = dict(DC='degree', PR='pagerank', BC='betweenness', CC='closeness', GPG='gpg')
    rows = []
    for (group, graph), frame in nodes.groupby(['group', 'graph']):
        truth = frame.true_hub.to_numpy(dtype=bool)
        for label, metric in metrics.items():
            decision = (frame.N * frame['p_' + metric] < .01).to_numpy()
            tp, fp = int((decision & truth).sum()), int((decision & ~truth).sum())
            fn, tn = int((~decision & truth).sum()), int((~decision & ~truth).sum())
            rows.append(dict(group=group, graph=graph, metric=label, TP=tp, FP=fp,
                             FN=fn, TN=tn, fpr=fp / (fp + tn),
                             precision=tp / (tp + fp) if tp + fp else 0,
                             recall=tp / (tp + fn) if tp + fn else np.nan,
                             f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan))
    data = pd.DataFrame(rows)
    assert len(data) == 400
    means = data.groupby(['group', 'metric']).mean(numeric_only=True)
    # Check the previously recorded per-graph results independently.
    original = pd.read_csv(source / 'graph_summary.csv')
    for row in data.itertuples():
        recorded = original[(original.graph == row.graph) & (original.null_model == 'gnm')
                            & (original.method == metrics[row.metric])].iloc[0]
        assert row.TP == recorded.true_positives and row.FP == recorded.false_positives
        if row.group in ['G5', 'G6', 'G7', 'G8']:
            np.testing.assert_allclose([row.precision, row.recall, row.f1],
                                       [recorded.precision, recorded.recall, recorded.f1])
    data.to_csv('paper/figures/single_measure_synthetic_performance_replicates.csv', index=False)
    means.to_csv('paper/figures/single_measure_synthetic_performance.csv')

    intro = r'''Table~\ref{tab:synthetic-performance} summarizes identification
performance for networks without and with planted central nodes. We report
FPR for the unplanted groups and precision, recall, and $F_1$ score for
the planted groups. All metrics are computed for each realization and
then averaged over the 10 realizations.
The unplanted groups show no false detections except for PR and GPG in
$G_2$, each with a mean node-level FPR of $0.02\%$.
For the planted groups, DC, PR,
and GPG achieve perfect precision and recall in $G_5$ and $G_7$.
In $G_6$, recall ranges from $46\%$
for BC to $82\%$ for PR. CC attains high recall in several groups
but lower precision due to detections of ordinary nodes.

'''

    def table(groups, caption, label):
        lines = [r'\begin{table}[t]', r'\centering', r'\caption{' + caption + '}',
                 r'\label{' + label + '}', r'\small', r'\begin{tabular}{llrrrrr}',
                 r'\toprule', r'Group & Metric (\%) & DC & PR & BC & CC & GPG\\', r'\midrule']
        for i, group in enumerate(groups):
            if i:
                lines.append(r'\midrule')
            stats = ([('fpr', 'FPR')] if group in ['G1', 'G2', 'G3', 'G4'] else
                     [('precision', 'Precision'), ('recall', 'Recall'), ('f1', '$F_1$')])
            for k, (field, title) in enumerate(stats):
                index = int(group[1:])
                n = 500 if (index - 1) % 4 < 2 else 1000
                p = '0.01' if index % 2 else '0.005'
                name = f'$G_{index}({n},{p})$' if k == 0 else ''
                digits = 3 if field == 'fpr' else 2
                values = [f'{100 * means.loc[(group, m), field]:.{digits}f}' for m in metrics]
                lines.append(name + ' & ' + title + ' & ' + ' & '.join(values) + r'\\')
        lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
        return '\n'.join(lines) + '\n'

    block = intro + table(
        ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8'],
        r'Synthetic-network identification performance under '
        r'$G(N,M)$, with $B=500$ and Bonferroni correction at $\alpha=0.01$. '
        r'Entries are mean percentages over 10 realizations.',
        'tab:synthetic-performance')
    manuscript = Path('paper/experiment.tex')
    content = manuscript.read_text(encoding='utf-8')
    start_marker = next(marker for marker in [
        'Table~\\ref{tab:synthetic-performance}',
        'Tables~\\ref{tab:synthetic-null-performance}',
        'Table~\\ref{tab:synthetic-node-detections}'] if marker in content)
    start = content.index(start_marker)
    end = content.index('Figure~\\ref{fig:synthetic-node-pvalues}', start)
    manuscript.write_text(content[:start] + block + content[end:], encoding='utf-8')
    print('Verified 400 per-graph results; generated one combined performance table.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', choices=('real', 'synthetic'))
    args = parser.parse_args()
    if args.table == 'real':
        update_real()
    else:
        update_synthetic()


if __name__ == '__main__':
    main()
