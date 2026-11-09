"""GNM hub-strength sweep: five single metrics and adaptive CRITIC Stouffer."""
import argparse
import json
from pathlib import Path
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from experiment_support.centrality import compute_multiple_scores_igraph
from experiment_support.ratio_sweep import target_graphs, classification_rates
from experiment_support.null_models import gnm_edges
from single_metric_experiment import METRIC_ORDER,upper_tail_p,edge_digest
from pvalue_fusion_experiment import critic,atomic_json

RATIOS=(1.,1.5,2.,3.,4.,5.,6.,8.)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-graphs',type=int,default=500)
    parser.add_argument('--calibration-graphs',type=int,default=500)
    parser.add_argument('--repetitions',type=int,default=10)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path,default=Path('experiment_results/strength_n100_m350_k4_critic_stouffer_gnm_v1'))
    args=parser.parse_args()
    if min(args.reference_graphs,args.calibration_graphs,args.repetitions)<1:parser.error('counts must be positive')
    root=args.output;root.mkdir(parents=True,exist_ok=True)
    settings=dict(version=1,n=100,m=350,k=4,ratios=list(RATIOS),repetitions=args.repetitions,
                  reference_graphs=args.reference_graphs,calibration_graphs=args.calibration_graphs,
                  seed=args.seed,alpha=.01,null_model='gnm',
                  null_sharing='same independent A and B ensembles for all fixed-N,M targets',
                  pairing='same hub identities and edge candidate permutations across ratios within replicate',
                  weighting='per-graph CRITIC on min-max p, sample SD and Pearson correlation',
                  decision='N * raw_p < alpha; precision=0 when no nodes are reported',
                  target_model='fixed M, calibrated marginal hub-related / ordinary edge probability ratio')
    sp=root/'settings.json'
    if sp.exists() and json.loads(sp.read_text())!=settings:raise ValueError('Incompatible settings')
    atomic_json(sp,settings)
    n,m,k=100,350,4
    def scores(edges):
        d=compute_multiple_scores_igraph(n,edges,METRIC_ORDER)
        return np.column_stack([d[metric] for metric in METRIC_ORDER])
    a_path=root/'reference_A.npz'
    if a_path.exists():
        with np.load(a_path) as x:reference=x['scores']
    else:
        rng=random.Random(f'{args.seed}:strength:k4:A:gnm:100:350')
        reference=np.array([scores(gnm_edges(n,m,rng)) for _ in range(args.reference_graphs)])
        np.savez_compressed(a_path,scores=reference)
    assert reference.shape==(args.reference_graphs,n,5)
    ordered=np.sort(reference.reshape(-1,5),axis=0)
    def pvalues(s):return np.column_stack([upper_tail_p(ordered[:,j],s[:,j],already_sorted=True) for j in range(5)])
    epsilon=1/(2*(len(ordered)+1))
    def combine(p):
        w,why=critic(p)
        return norm.isf(np.clip(p,epsilon,1-epsilon))@w/np.linalg.norm(w),w,why
    b_path=root/'calibration_B.npz'
    if b_path.exists():
        with np.load(b_path) as x:
            calibration=x['scores'];bweights=x['weights'];fallback=x['fallback']
    else:
        rng=random.Random(f'{args.seed}:strength:k4:B:gnm:100:350')
        calibration=[];bweights=[];fallback=[]
        for i in range(args.calibration_graphs):
            s,w,why=combine(pvalues(scores(gnm_edges(n,m,rng))))
            calibration.append(s);bweights.append(w);fallback.append(why)
            if (i+1)%100==0:print('B',i+1,flush=True)
        calibration=np.array(calibration);bweights=np.array(bweights);fallback=np.array(fallback)
        np.savez_compressed(b_path,scores=calibration,weights=bweights,fallback=fallback)
    assert calibration.shape==(args.calibration_graphs,n)
    node_rows=[];graph_rows=[];weight_rows=[];targets=[];edge_rows=[]
    methods=[*METRIC_ORDER,'critic_stouffer']
    for ratio,rep,network in target_graphs(n,m,k,RATIOS,args.repetitions,args.seed):
        assert network.n==n and network.m==m and len(network.hubs)==k
        s=scores(network.edges);p=pvalues(s);t,w,why=combine(p)
        fused=upper_tail_p(calibration.ravel(),t)
        weight_rows.append(dict(ratio=ratio,repetition=rep,fallback=why,**dict(zip(METRIC_ORDER,w))))
        targets.append(dict(graph=network.name,ratio=ratio,repetition=rep,digest=edge_digest(network),
                            hubs=sorted(network.hubs),hub_probability=network.hub_probability,
                            ordinary_probability=network.background_probability))
        edge_rows.extend(dict(graph=network.name,source=u,target=v) for u,v in network.edges)
        for j,method in enumerate(methods):
            pv=p[:,j] if j<5 else fused
            score=s[:,j] if j<5 else t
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
    pd.DataFrame(weight_rows).to_csv(root/'target_weights.csv',index=False)
    pd.DataFrame(edge_rows).to_csv(root/'target_edges.csv',index=False)
    atomic_json(root/'targets.json',targets)
    pd.DataFrame(bweights,columns=METRIC_ORDER).assign(fallback=fallback).to_csv(root/'calibration_weights.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(16,4.7),constrained_layout=True)
    labels=['Degree (DC)','PageRank (PR)','Betweenness (BC)','Closeness (CC)','Geometric potential gain (GPG)','CRITIC Stouffer']
    for ax,metric,title in zip(axes,['recall','precision','f1'],['Recall','Precision','F1 Score']):
        for j,(method,label) in enumerate(zip(methods,labels)):
            selected=summary[summary.method==method].sort_values('ratio')
            ax.plot(selected.ratio,selected[metric+'_mean'],marker='D' if j==5 else 'o',
                    lw=2.3 if j==5 else 1.5,label=label,color=f'C{j}')
        ax.set(title='GNM — '+title,xlabel='Central strength (hub / ordinary edge probability ratio)',ylabel=title,ylim=(-.02,1.04),xticks=RATIOS)
        ax.tick_params(axis='x',labelrotation=35)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8,loc='best')
    fig.suptitle(f'N=100, M=350, 4 planted hubs; {args.repetitions} paired replicates per ratio',fontsize=11)
    fig.savefig(root/'comparison.png',dpi=300,bbox_inches='tight');plt.close(fig)
    lines=['# GNM strength sweep: five metrics and CRITIC Stouffer','',
           f'N=100, M=350, K=4; ratios={RATIOS}; {args.repetitions} paired replicates per ratio.',
           f'A={args.reference_graphs}, B={args.calibration_graphs}, independent streams shared across all targets because GNM(N,M) is identical.',
           'Strength is an edge-probability ratio, not a centrality weight. Exact edge count is held fixed.',
           'CRITIC weights are recomputed for each target and B graph; B empirical right tail calibrates fusion.',
           'Means are calculated per graph, then averaged across replicates. Precision is zero when no nodes are detected.',
           'At ratio 1 the four designated nodes have no structural advantage; interpret this as a no-signal reference.',
           'Only GNM and CRITIC Stouffer fusion are included. No PDF files are generated.','',
           '| Ratio | Method | Recall | Precision | F1 |','|---|---|---:|---:|---:|']
    for r in summary.itertuples():lines.append(f'| {r.ratio:g} | {r.method} | {r.recall_mean:.4f} | {r.precision_mean:.4f} | {r.f1_mean:.4f} |')
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Results:',root.resolve(),flush=True)


if __name__=='__main__':main()
