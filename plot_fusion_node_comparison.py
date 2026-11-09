"""Compare single-metric and fusion node evidence and set membership (PNG only)."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from pvalue_fusion_experiment import DATASETS, METHODS, METRIC_ORDER, MODELS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('experiment_results/critic_fusion_a500_b500_v1'))
    args=parser.parse_args()
    data=pd.read_csv(args.root/'node_results.csv',dtype={'node':str})
    methods=[*METRIC_ORDER,*METHODS]
    labels=['DC','PR','BC','CC','GPG','Equal F','Equal S','CRITIC F','CRITIC S']
    output=args.root/'node_comparison'
    output.mkdir(parents=True,exist_ok=True)
    overlap,membership=[],[]
    for dataset in DATASETS:
        group=data[data.dataset==dataset]
        index=group[['node_index','node','known_hub']].drop_duplicates().set_index('node_index')
        ranking=group.groupby(['model','method']).raw_p.rank(method='average')
        order=group.assign(mean_rank=ranking).groupby('node_index').mean_rank.mean().sort_values(kind='stable').index
        index=index.loc[order]
        n=len(index)
        fig=plt.figure(figsize=(19,8.5),constrained_layout=True)
        grid=fig.add_gridspec(1,6,width_ratios=[9,2,9,2,9,2])
        evidence_axes=[]
        vmax=-np.log10(group.raw_p.min())
        for col,model in enumerate(MODELS):
            frame=group[group.model==model]
            if frame.duplicated(['node_index','method']).any():
                raise ValueError('Duplicate node/method')
            p=frame.pivot(index='node_index',columns='method',values='raw_p').loc[order,methods]
            sig=frame.pivot(index='node_index',columns='method',values='significant').loc[order,methods].to_numpy(bool)
            assert p.shape==(n,9) and np.isfinite(p.to_numpy()).all()
            union=sig[:,:5].any(axis=1)
            intersection=sig[:,:5].all(axis=1)
            ax=fig.add_subplot(grid[0,2*col]);evidence_axes.append(ax)
            im=ax.imshow(-np.log10(p.to_numpy()),aspect='auto',cmap='viridis',vmin=0,vmax=vmax,interpolation='nearest')
            yy,xx=np.where(sig)
            ax.scatter(xx,yy,marker='x',s=10 if n<=70 else 4,color='red',linewidths=.65)
            ax.axvline(4.5,color='white',lw=1.4)
            ax.set(xticks=range(9),xticklabels=labels,title=model)
            ax.tick_params(axis='x',labelrotation=65,labelsize=8)
            if n<=70:
                ticks=np.arange(n)
            else:
                ticks=np.unique(np.linspace(0,n-1,22).astype(int))
            names=[str(index.iloc[i].node)+(' *' if pd.notna(index.iloc[i].known_hub) and bool(index.iloc[i].known_hub) else '') for i in ticks]
            ax.set(yticks=ticks,yticklabels=names,ylabel='Node (* planted/literature hub)')
            ax.tick_params(axis='y',labelsize=6)
            sets_ax=fig.add_subplot(grid[0,2*col+1])
            sets_ax.imshow(np.column_stack([union,intersection]),aspect='auto',cmap=ListedColormap(['#f1f1f1','#333333']),vmin=0,vmax=1,interpolation='nearest')
            sets_ax.set(xticks=[0,1],xticklabels=['Union','Intersection'],yticks=[],title='Single sets',ylim=ax.get_ylim())
            sets_ax.tick_params(axis='x',labelrotation=65,labelsize=8)
            for i,node_idx in enumerate(order):
                record=dict(dataset=dataset,model=model,node=index.loc[node_idx,'node'],node_index=node_idx,
                            single_union=bool(union[i]),single_intersection=bool(intersection[i]))
                record.update(dict(zip(methods,sig[i].tolist())))
                membership.append(record)
            for j,method in enumerate(METHODS,5):
                detected=sig[:,j]
                overlap.append(dict(dataset=dataset,model=model,method=method,
                                    fusion_count=int(detected.sum()),single_union_count=int(union.sum()),
                                    single_intersection_count=int(intersection.sum()),
                                    fusion_in_union=int((detected&union).sum()),
                                    fusion_outside_union=int((detected&~union).sum()),
                                    union_not_fusion=int((~detected&union).sum()),
                                    fusion_in_intersection=int((detected&intersection).sum()),
                                    intersection_not_fusion=int((~detected&intersection).sum())))
        fig.colorbar(im,ax=evidence_axes,label='-log10(raw p)',shrink=.65,fraction=.018,pad=.02)
        fig.suptitle(f'{dataset}: five single metrics and four fusion methods, all {n} nodes\nRed x = Bonferroni significant; F = Fisher, S = Stouffer; dark side cells = membership in single-metric union/intersection',fontsize=11)
        fig.savefig(output/f'{dataset}_single_fusion_nodes.png',dpi=300,bbox_inches='tight')
        plt.close(fig)
        print(dataset,'complete',flush=True)
    pd.DataFrame(overlap).to_csv(output/'set_overlap.csv',index=False)
    pd.DataFrame(membership).to_csv(output/'node_membership.csv',index=False)
    (output/'README.txt').write_text('All evidence comes from the SAME fusion experiment A reference samples.\nSingle union: significant in at least one of the five single metrics.\nSingle intersection: significant in ALL five single metrics.\nF/S are empirically calibrated Fisher/Stouffer methods. Red x: N*raw_p < alpha.\nRows use a shared ordering across null models, based on mean within-method/model p-value rank. All nodes are included; larger networks have sparse labels.\nColors share a scale within each dataset. Single-set side columns are binary; they are not p-values.\nnode_membership.csv gives every node and method membership; set_overlap.csv compares each fusion set with single union/intersection.\n',encoding='utf-8')


if __name__=='__main__':
    main()
