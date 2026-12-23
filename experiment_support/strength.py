"""GNM hub-strength sweep: five individual centrality measures."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
from experiment_support import LOCAL_PLOTS
import pandas as pd
from experiment_support.centrality import compute_multiple_scores_igraph
from experiment_support.ratio_sweep import target_graphs, classification_rates
from experiment_support.null_models import gnm_edges
from single_metric_experiment import METRIC_ORDER,upper_tail_p,edge_digest


def atomic_json(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


RATIOS=(1.,1.5,2.,3.,4.,5.,6.,8.)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-graphs',type=int,default=500)
    parser.add_argument('--repetitions',type=int,default=10)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--hubs', type=int, choices=[3,4], default=4)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    k=args.hubs
    ratios=RATIOS+(10.,) if k==3 else RATIOS
    if min(args.reference_graphs,args.repetitions)<1:parser.error('counts must be positive')
    root=args.output or Path(f'experiment_results/strength_n100_m350_k{k}_five_metrics_gnm_v1')
    root.mkdir(parents=True,exist_ok=True)
    settings=dict(version=1,n=100,m=350,k=k,ratios=list(ratios),repetitions=args.repetitions,
                  reference_graphs=args.reference_graphs,
                  seed=args.seed,alpha=.01,null_model='gnm',
                  null_sharing='same reference ensemble for all fixed-N,M targets',
                  pairing='same hub identities and edge candidate permutations across ratios within replicate',
                  decision='N * raw_p < alpha; precision=0 when no nodes are reported',
                  target_model='fixed M, calibrated marginal hub-related / ordinary edge probability ratio')
    sp=root/'settings.json'
    if sp.exists() and json.loads(sp.read_text())!=settings:raise ValueError('Incompatible settings')
    atomic_json(sp,settings)
    n,m=100,350
    def scores(edges):
        d=compute_multiple_scores_igraph(n,edges,METRIC_ORDER)
        return np.column_stack([d[metric] for metric in METRIC_ORDER])
    a_path=root/'reference_A.npz'
    if a_path.exists():
        with np.load(a_path) as x:reference=x['scores']
    else:
        rng=random.Random(f'{args.seed}:strength:k{k}:A:gnm:100:350')
        reference=np.array([scores(gnm_edges(n,m,rng)) for _ in range(args.reference_graphs)])
        np.savez_compressed(a_path,scores=reference)
    assert reference.shape==(args.reference_graphs,n,5)
    ordered=np.sort(reference.reshape(-1,5),axis=0)
    def pvalues(s):return np.column_stack([upper_tail_p(ordered[:,j],s[:,j],already_sorted=True) for j in range(5)])
    node_rows=[];graph_rows=[];targets=[];edge_rows=[]
    methods=METRIC_ORDER
    for ratio,rep,network in target_graphs(n,m,k,ratios,args.repetitions,args.seed):
        assert network.n==n and network.m==m and len(network.hubs)==k
        s=scores(network.edges);p=pvalues(s)
        targets.append(dict(graph=network.name,ratio=ratio,repetition=rep,digest=edge_digest(network),
                            hubs=sorted(network.hubs),hub_probability=network.hub_probability,
                            ordinary_probability=network.background_probability))
        edge_rows.extend(dict(graph=network.name,source=u,target=v) for u,v in network.edges)
        for j,method in enumerate(methods):
            pv=p[:,j]
            score=s[:,j]
            mask=n*pv<.01
            tp=sum(mask[i] for i in network.hubs);fp=int(mask.sum()-tp);fn=k-tp
            recall,precision,f1=classification_rates(tp,fp,fn)
            graph_rows.append(dict(ratio=ratio,repetition=rep,graph=network.name,method=method,
                                   reported_nodes=int(mask.sum()),true_positives=int(tp),false_positives=fp,
                                   recall=recall,precision=precision,f1=f1))
            for i in range(n):node_rows.append(dict(graph=network.name,ratio=ratio,repetition=rep,
                                                    method=method,node=i,true_hub=i in network.hubs,
                                                    score=score[i],raw_p=pv[i],bonferroni_p=min(n*pv[i],1),significant=bool(mask[i])))
    graphs=pd.DataFrame(graph_rows)
    summary=graphs.groupby(['ratio','method'],sort=True)[['recall','precision','f1','reported_nodes','false_positives']].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in summary.columns]
    graphs.to_csv(root/'graph_results.csv',index=False)
    summary.to_csv(root/'summary.csv',index=False)
    pd.DataFrame(node_rows).to_csv(root/'node_results.csv',index=False)
    pd.DataFrame(edge_rows).to_csv(root/'target_edges.csv',index=False)
    atomic_json(root/'targets.json',targets)
    if LOCAL_PLOTS:
        from plot.figures import write_strength
        write_strength(root, summary, methods, ratios, k, args.repetitions)
    lines=['# GNM strength sweep: five metrics','',
           f'N=100, M=350, K={k}, ratios={ratios}, {args.repetitions} paired replicates per ratio.',
           f'All targets share {args.reference_graphs} GNM reference graphs.',
           'Strength is an edge-probability ratio. Exact edge count is held fixed.',
           'Means are calculated per graph, then averaged across replicates. Precision is zero when no nodes are detected.',
           'At ratio 1 the designated nodes have no structural advantage.',
           '| Ratio | Method | Recall | Precision | F1 |','|---|---|---:|---:|---:|']
    for r in summary.itertuples():lines.append(f'| {r.ratio:g} | {r.method} | {r.recall_mean:.4f} | {r.precision_mean:.4f} | {r.f1_mean:.4f} |')
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Results:',root.resolve(),flush=True)


if __name__=='__main__':main()
