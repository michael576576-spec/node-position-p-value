"""Test existing pooled-node p-values on the Varshney connectome."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from experiment_support import LOCAL_PLOTS
from single_metric_experiment import Case, MODELS, METRIC_ORDER, run_case, edge_digest
from experiment_support.network_core import Network

HUBS = {'AVAL','AVAR','AVBL','AVBR','AVDL','AVDR','AVEL','AVER','PVCL','PVCR','DVA'}


def download_connectome():
    root = Path('network/celegans_varshney2011')
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    repository = 'lrvarshney/elegans'
    request = urllib.request.Request(
        f'https://api.github.com/repos/{repository}/commits/master',
        headers={'User-Agent': 'connectome-data-download'})
    with urllib.request.urlopen(request, timeout=60) as response:
        revision = json.load(response)['sha']
    files = []
    for name in ['ConnOrdered_040903.mat', 'NeuronTypeOrdered_040903.mat',
                 'A_sendjoint.mat', 'README.md', 'datareader.m']:
        url = f'https://raw.githubusercontent.com/{repository}/{revision}/{name}'
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        (raw/name).write_bytes(content)
        files.append({'file':name,'url':url,'bytes':len(content),
                      'sha256':hashlib.sha256(content).hexdigest()})
        print(name, len(content), flush=True)
    (root/'source.json').write_text(json.dumps({
        'repository':repository,'revision':revision,'files':files,
        'citation':'Varshney et al. (2011), Structural properties of the Caenorhabditis elegans neuronal network, doi:10.1371/journal.pcbi.1001066',
        'hub_reference':'Towlson et al. (2013), doi:10.1523/JNEUROSCI.3784-12.2013',
    }, indent=2), encoding='utf-8')
    print('Saved:',root.resolve())


def load_connectome():
    source = Path('network/celegans_varshney2011/raw/ConnOrdered_040903.mat')
    original = loadmat(source, simplify_cells=True, spmatrix=False)
    labels = [str(s) for s in original['Neuron_ordered']]
    matrices = [original[k].toarray() for k in ['A_init_t_ordered','Ag_t_ordered']]
    if any(a.shape != (279,279) or not np.isfinite(a).all() or (a<0).any() for a in matrices):
        raise ValueError('Invalid connectivity matrices')
    a, b = matrices
    adjacency = (a>0)|(a.T>0)|(b>0)|(b.T>0)
    np.fill_diagonal(adjacency, False)
    edges = tuple(zip(*[x.tolist() for x in np.where(np.triu(adjacency,1))]))
    assert len(set(labels)) == 279 and len(edges) == 2287 and HUBS <= set(labels)
    network = Network('celegans_varshney2011',279,edges,frozenset(i for i,n in enumerate(labels) if n in HUBS),len(edges),11,None,None)
    return network, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-graphs', type=int, default=500)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--output', type=Path, default=Path('experiment_results/celegans_varshney2011_a500_v1'))
    parser.add_argument('--download-only', action='store_true', help='Download the connectome and exit.')
    args = parser.parse_args()
    if args.download_only:
        download_connectome()
        return
    if args.reference_graphs < 1 or args.workers < 1:
        parser.error('counts must be positive')
    network, labels = load_connectome()
    source = Path('network/celegans_varshney2011/raw/ConnOrdered_040903.mat')
    digest = edge_digest(network)
    settings = dict(version='celegans_single_metric_v1',reference_graphs=args.reference_graphs,
                    alpha=.01,models=MODELS,metrics=METRIC_ORDER,target_sha256=digest,
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    projection='union of chemical and gap connections, undirected binary, no self-loops',
                    hub_names=sorted(HUBS),pooling='all_null_nodes_per_target',tail='greater_or_equal',
                    correction='Bonferroni over 279 nodes separately per metric and model',
                    seed_rule='20261031:celegans_varshney2011:{model}:{target_sha256}')
    root = args.output
    root.mkdir(parents=True,exist_ok=True)
    settings_path = root/'settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text()) != json.loads(json.dumps(settings)):
        raise ValueError('Settings differ; choose another output directory')
    settings_path.write_text(json.dumps(settings,indent=2))
    pd.DataFrame(
        [(labels[u], labels[v]) for u, v in network.edges],
        columns=['source', 'target'],
    ).to_csv(root / 'target_edges.csv', index=False)
    cases = [Case('real',network.name,'connectome','literature_annotated',model,.01,
                  f'20261031:{network.name}:{model}:{digest}',digest,network=network) for model in MODELS]
    paths = {c.model:root/'checkpoints'/f'{c.model}.json' for c in cases}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = []
        for case in cases:
            path = paths[case.model]
            if path.exists():
                payload = json.loads(path.read_text())
                if payload['case']['target_sha256'] != digest or payload['reference_graphs'] != args.reference_graphs or payload['case']['reference_seed'] != case.reference_seed:
                    raise ValueError(f'Incompatible checkpoint {path}')
            else:
                jobs.append(executor.submit(run_case,case,args.reference_graphs,path))
        for future in as_completed(jobs):
            print('Completed',future.result(),flush=True)
    frames = []
    for model in MODELS:
        frame = pd.DataFrame(json.loads(paths[model].read_text())['nodes'])
        assert len(frame)==279 and not frame.node_index.duplicated().any()
        frame['node'] = frame.node_index.map(dict(enumerate(labels)))
        frame = frame.drop(columns='true_hub')
        frame['literature_rich_club'] = frame.node.isin(HUBS)
        frames.append(frame)
    nodes = pd.concat(frames,ignore_index=True)
    summaries, significant = [], []
    for model in MODELS:
        frame = nodes[nodes.null_model==model]
        for metric in METRIC_ORDER:
            p = frame['p_'+metric]
            assert np.isfinite(p).all() and (p>0).all() and (p<=1).all()
            detected = frame[p*279 < .01]
            hits = detected[detected.literature_rich_club]
            summaries.append(dict(null_model=model,metric=metric,significant_nodes=len(detected),
                                  literature_hubs_detected=len(hits),literature_hub_coverage=len(hits)/11,
                                  other_detected_nodes=len(detected)-len(hits),
                                  detected_hub_names=';'.join(sorted(hits.node))))
            for _,r in detected.iterrows():
                significant.append(dict(null_model=model,metric=metric,node=r.node,
                                        literature_rich_club=r.literature_rich_club,
                                        score=r['score_'+metric],raw_p=r['p_'+metric],
                                        bonferroni_p=min(1.,279*r['p_'+metric])))
    summary = pd.DataFrame(summaries)
    nodes.to_csv(root/'node_results.csv',index=False)
    nodes[nodes.literature_rich_club].to_csv(root/'literature_hubs.csv',index=False)
    summary.to_csv(root/'summary.csv',index=False)
    pd.DataFrame(significant,columns=['null_model','metric','node','literature_rich_club','score','raw_p','bonferroni_p']).to_csv(root/'significant_nodes.csv',index=False)
    if LOCAL_PLOTS:
        from plot.figures import write_celegans
        write_celegans(root, nodes, HUBS, MODELS, METRIC_ORDER)
    report=['# C. elegans single-centrality experiment','',
            '279 neurons, 2287 undirected unweighted edges; chemical + gap junction union, self-loops removed.',
            f'{args.reference_graphs} null graphs/model. Upper-tail smoothed pooled-node p-values; 279*p < 0.01.',
            'The 11 literature rich-club neurons are an external comparison set, not a complete binary ground truth. Other detected nodes are not automatically false positives.',
            'Configuration DC uses pooled null nodes, not a node-specific degree-conditioned test.','',
            '| Model | Metric | Significant nodes | Literature hubs detected / 11 | Names |',
            '|---|---|---:|---:|---|']
    for r in summary.itertuples():
        report.append(f'| {r.null_model} | {r.metric} | {r.significant_nodes} | {r.literature_hubs_detected} | {r.detected_hub_names} |')
    (root/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(summary.to_string(index=False),flush=True)
    print('Results:',root.resolve())


if __name__=='__main__':
    main()
