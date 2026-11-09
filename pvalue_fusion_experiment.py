"""Empirically calibrated equal/CRITIC Fisher and Stouffer experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy.stats import norm
from single_metric_experiment import (Case, MODELS, METRIC_ORDER, make_cases, target_data,
                                     null_edges, edge_digest, upper_tail_p, _ranking_quality)
from experiment_support.centrality import compute_multiple_scores_igraph
from run_celegans_experiment import load_connectome

METHODS = ['equal_fisher','equal_stouffer','critic_fisher','critic_stouffer']
DATASETS = ['G1_rep01','G5_rep01','karate','dolphins','usair','celegans_varshney2011']


def critic(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or len(p) < 2 or not np.isfinite(p).all() or (p <= 0).any() or (p > 1).any():
        raise ValueError('Invalid CRITIC p matrix')
    span = np.ptp(p, axis=0)
    active = span > 1e-14
    weights = np.zeros(p.shape[1])
    count = int(active.sum())
    if count == 0:
        return np.ones(p.shape[1])/p.shape[1], 'all_constant'
    if count == 1:
        weights[active] = 1
        return weights, 'one_active'
    z = (p[:,active]-p[:,active].min(axis=0))/span[active]
    r = np.clip(np.corrcoef(z,rowvar=False),-1,1)
    information = z.std(axis=0,ddof=1) * np.maximum(0,(1-r).sum(axis=1))
    if information.sum() <= 1e-12:
        weights[active] = 1/count
        reason = 'zero_information'
    else:
        weights[active] = information/information.sum()
        reason = 'constant_columns_excluded' if count < p.shape[1] else ''
    return weights, reason


def fusion(p, weights, epsilon):
    mask = weights > 0
    fisher = -2*(np.log(p[:,mask])@weights[mask])
    stouffer = norm.isf(np.clip(p[:,mask],epsilon,1-epsilon))@weights[mask]/np.linalg.norm(weights)
    return fisher, stouffer


def all_scores(p, epsilon):
    weights, reason = critic(p)
    return np.column_stack((*fusion(p,np.ones(p.shape[1])/p.shape[1],epsilon),
                            *fusion(p,weights,epsilon))), weights, reason


def atomic_json(path, value):
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def run_one(case, labels, config, root):
    network, _ = target_data(case)
    directory = root/case.name/case.model
    directory.mkdir(parents=True,exist_ok=True)
    settings = dict(config, dataset=case.name, model=case.model, target_digest=edge_digest(network),
                    source_digest=case.target_sha256, labels=labels)
    signature = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    done = directory/'checkpoint.json'
    if done.exists():
        if json.loads(done.read_text())['signature'] != signature:
            raise ValueError(f'Incompatible checkpoint: {directory}')
        return str(directory)
    sp = directory/'settings.json'
    if sp.exists() and json.loads(sp.read_text()) != settings:
        raise ValueError(f'Incompatible settings: {directory}')
    atomic_json(sp,settings)
    n, k = network.n, len(METRIC_ORDER)
    offsets = [i*(2*n-i-1)//2 for i in range(n)]
    seeds = {stage:f'{config["seed"]}:{stage}:{case.name}:{case.model}:{settings["target_digest"]}' for stage in ['A','B']}
    observed_dict = compute_multiple_scores_igraph(n,network.edges,METRIC_ORDER)
    observed = np.column_stack([observed_dict[m] for m in METRIC_ORDER])
    raw_path = directory/'reference_A.npz'
    if raw_path.exists():
        with np.load(raw_path) as saved:
            reference = saved['scores']
    else:
        rng = random.Random(seeds['A'])
        reference = np.empty((config['reference_graphs'],n,k))
        for b in range(len(reference)):
            scores = compute_multiple_scores_igraph(n,null_edges(case,network,rng,offsets),METRIC_ORDER)
            reference[b] = np.column_stack([scores[m] for m in METRIC_ORDER])
        tmp = directory/'reference_A.tmp.npz'
        np.savez_compressed(tmp,scores=reference)
        os.replace(tmp,raw_path)
    assert reference.shape == (config['reference_graphs'],n,k)
    sorted_reference = np.sort(reference.reshape(-1,k),axis=0)
    def pvalues(scores):
        return np.column_stack([upper_tail_p(sorted_reference[:,j],scores[:,j],already_sorted=True) for j in range(k)])
    target_p = pvalues(observed)
    epsilon = 1/(2*(len(sorted_reference)+1))
    target_scores, weights, reason = all_scores(target_p,epsilon)
    rng = random.Random(seeds['B'])
    calibration = np.empty((config['calibration_graphs'],n,4))
    weight_rows = [dict(stage='target',graph_index=-1,fallback=reason,**dict(zip(METRIC_ORDER,weights.tolist())))]
    for b in range(len(calibration)):
        scores = compute_multiple_scores_igraph(n,null_edges(case,network,rng,offsets),METRIC_ORDER)
        p = pvalues(np.column_stack([scores[m] for m in METRIC_ORDER]))
        calibration[b], w, why = all_scores(p,epsilon)
        weight_rows.append(dict(stage='B',graph_index=b,fallback=why,**dict(zip(METRIC_ORDER,w.tolist()))))
        if (b+1)%100 == 0:
            print(f'{case.name}/{case.model}: B {b+1}/{len(calibration)}',flush=True)
    assert np.isfinite(calibration).all() and np.isfinite(target_scores).all()
    final_p = np.column_stack([upper_tail_p(calibration[:,:,j].ravel(),target_scores[:,j]) for j in range(4)])
    rows, summaries = [], []
    known = network.hubs
    annotated = case.suite == 'benchmark' or case.name == 'celegans_varshney2011'
    for j,method in enumerate([*METRIC_ORDER,*METHODS]):
        p = target_p[:,j] if j<k else final_p[:,j-k]
        score = observed[:,j] if j<k else target_scores[:,j-k]
        reported = n*p<config['alpha']
        hits = sum(reported[i] for i in known)
        ordered = sorted([{'node_index':i,'score':float(score[i])} for i in range(n)],key=lambda r:(-r['score'],r['node_index']))
        ap, pk = _ranking_quality(ordered,set(known))
        record = dict(dataset=case.name,model=case.model,method=method,N=n,M=network.m,
                      reported_nodes=int(reported.sum()),known_hubs=len(known) if annotated else None,
                      known_detected=int(hits) if annotated else None,
                      coverage=float(hits/len(known)) if known else None,
                      average_precision=ap if np.isfinite(ap) else None,precision_at_k=pk if np.isfinite(pk) else None)
        if case.suite=='benchmark':
            tp,fp,fn=int(hits),int(reported.sum()-hits),len(known)-int(hits)
            record.update(false_positives=fp,precision=tp/(tp+fp) if tp+fp else 0,
                          recall=tp/(tp+fn) if tp+fn else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        summaries.append(record)
        ranks = {r['node_index']:rank for rank,r in enumerate(ordered,1)}
        for i in range(n):
            rows.append(dict(dataset=case.name,model=case.model,method=method,node=labels[i],node_index=i,
                             known_hub=i in known if annotated else None,score=float(score[i]),
                             raw_p=float(p[i]),bonferroni_p=float(min(1,n*p[i])),significant=bool(reported[i]),rank=ranks[i]))
    pd.DataFrame(rows).to_csv(directory/'nodes.csv',index=False)
    pd.DataFrame(summaries).to_csv(directory/'summary.csv',index=False)
    pd.DataFrame(weight_rows).to_csv(directory/'weights.csv',index=False)
    np.savez_compressed(directory/'calibration_B.npz',scores=calibration,target_scores=target_scores,
                        target_p=target_p,target_centrality=observed)
    atomic_json(done,dict(signature=signature,seeds=seeds,epsilon=epsilon))
    return str(directory)


def collect(root, directories, datasets, models):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    settings = json.loads((Path(directories[0])/'settings.json').read_text())
    nodes = pd.concat([pd.read_csv(Path(d)/'nodes.csv') for d in directories],ignore_index=True)
    summary = pd.concat([pd.read_csv(Path(d)/'summary.csv') for d in directories],ignore_index=True)
    weights = pd.concat([pd.read_csv(Path(d)/'weights.csv').assign(dataset=Path(d).parent.name,model=Path(d).name) for d in directories],ignore_index=True)
    nodes.to_csv(root/'node_results.csv',index=False)
    nodes[nodes.significant].to_csv(root/'significant_nodes.csv',index=False)
    summary.to_csv(root/'summary.csv',index=False)
    weights.to_csv(root/'weights.csv',index=False)
    for dataset in datasets:
        fig,axes=plt.subplots(len(models),2,figsize=(11,3.5*len(models)),squeeze=False,constrained_layout=True)
        for row,model in enumerate(models):
            tail_fraction = 0.
            for method in METHODS:
                x=np.sort(nodes[(nodes.dataset==dataset)&(nodes.model==model)&(nodes.method==method)].raw_p)
                tail_fraction = max(tail_fraction, float(np.mean(x <= .1)))
                for ax in axes[row]:
                    ax.step(np.r_[0,x],np.r_[0,np.arange(1,len(x)+1)/len(x)],where='post',label=method)
                axes[row,1].set_xscale('log')
            n=len(x)
            for ax in axes[row]:
                ax.axvline(settings['alpha']/n,color='black',ls=':',label='Bonferroni threshold')
                ax.set(title=model,xlabel='Raw empirical fusion p',ylabel='Fraction of nodes',ylim=(0,1))
            axes[row,0].set_xlim(0,1)
            axes[row,1].set_xlim(1/(1+settings['calibration_graphs']*n)/2,.1)
            axes[row,1].set_ylim(0,min(1.,max(.1,tail_fraction*1.1)))
        axes[0,0].legend(fontsize=7)
        fig.suptitle(dataset)
        fig.savefig(root/f'{dataset}_fusion_ecdf.png',dpi=300)
        plt.close(fig)
    fig,axes=plt.subplots(len(models),1,figsize=(12,3*len(models)),squeeze=False,constrained_layout=True)
    for ax,model in zip(axes[:,0],models):
        w=weights[(weights.stage=='target')&(weights.model==model)].set_index('dataset').loc[datasets,list(METRIC_ORDER)]
        w.plot.bar(stacked=True,ax=ax,title=model,rot=20,ylim=(0,1),ylabel='CRITIC weight')
        ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8)
    fig.savefig(root/'target_weights.png',dpi=300);plt.close(fig)
    fig,axes=plt.subplots(len(models),1,figsize=(14,3.5*len(models)),squeeze=False,constrained_layout=True)
    for ax,model in zip(axes[:,0],models):
        table=summary[summary.model==model].pivot(index='dataset',columns='method',values='reported_nodes').reindex(datasets)
        table.plot.bar(ax=ax,title=model,rot=20,ylabel='Significant nodes')
        ax.legend(fontsize=6,ncol=3)
    fig.savefig(root/'significant_counts.png',dpi=300);plt.close(fig)
    lines=['# Empirical p-value fusion with adaptive CRITIC','',
           'A and B streams are independent; both models are fitted to the observed target. All null nodes are pooled.',
           'CRITIC uses min-max normalized raw p, sample SD and Pearson correlation; weights are recomputed for EACH B graph.',
           'Fisher = -2 sum(w log p). Stouffer = sum(w norm.isf(p))/sqrt(sum(w^2)); clipping applies only to Stouffer.',
           'Final inference uses the smoothed B empirical right tail, never analytic chi-square/normal tails.',
           'Bonferroni controls the node comparison family separately per method; no joint correction over methods.',
           'Literature hubs are an incomplete external comparison set. Other detected neurons are not false positives.',
           'This plug-in pooled-node experiment does not establish exact finite-sample error control. G1 is one realization only.',
           '', '| Dataset | Model | Method | Significant | Known hubs detected |','|---|---|---|---:|---:|']
    for r in summary[summary.method.isin(METHODS)].itertuples():
        lines.append(f'| {r.dataset} | {r.model} | {r.method} | {r.reported_nodes} | {r.known_detected} |')
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--reference-graphs',type=int,default=500)
    parser.add_argument('--calibration-graphs',type=int,default=500)
    parser.add_argument('--alpha',type=float,default=.01)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path,default=Path('experiment_results/critic_fusion_a500_b500_v1'))
    args=parser.parse_args()
    if min(args.reference_graphs,args.calibration_graphs,args.workers)<1 or not 0<args.alpha<1:
        parser.error('Positive counts and alpha in (0,1) required')
    cases=[]
    for suite in ['benchmark','real']:
        for case in make_cases(suite):
            if case.name in args.datasets and case.model in args.models:
                network,labels=target_data(case)
                cases.append((replace(case,alpha=args.alpha),labels))
    if 'celegans_varshney2011' in args.datasets:
        network,labels=load_connectome()
        for model in args.models:
            cases.append((Case('real',network.name,'connectome','literature_annotated',model,args.alpha,'',edge_digest(network),network=network),labels))
    assert len(cases)==len(args.datasets)*len(args.models)
    config=dict(version='critic_fusion_v1',reference_graphs=args.reference_graphs,
                calibration_graphs=args.calibration_graphs,alpha=args.alpha,seed=args.seed)
    directories=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs=[executor.submit(run_one,c,l,config,args.output) for c,l in cases]
        for job in as_completed(jobs):
            directories.append(job.result());print(f'Completed {len(directories)}/{len(jobs)}: {directories[-1]}',flush=True)
    collect(args.output,directories,args.datasets,args.models)
    print('Results:',args.output.resolve(),flush=True)


if __name__=='__main__':
    main()
