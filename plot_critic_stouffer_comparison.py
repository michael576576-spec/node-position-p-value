"""Compare five single metrics with CRITIC Stouffer using the same experiment."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pvalue_fusion_experiment import DATASETS, MODELS, METRIC_ORDER


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('experiment_results/critic_fusion_a500_b500_v1'))
    parser.add_argument('--output',type=Path,default=Path('experiment_results/pvalue_comparison/critic_stouffer_comparison'))
    args=parser.parse_args()
    methods=[*METRIC_ORDER,'critic_stouffer']
    labels=['DC','PageRank','BC','CC','GPG','CRITIC–Stouffer']
    data=pd.read_csv(args.input/'node_results.csv',dtype={'node':str})
    data=data[data.method.isin(methods)].copy()
    summary=pd.read_csv(args.input/'summary.csv')
    summary=summary[summary.method.isin(methods)]
    args.output.mkdir(parents=True,exist_ok=True)
    data.to_csv(args.output/'node_results.csv',index=False)
    summary.to_csv(args.output/'summary.csv',index=False)
    records=[]
    for dataset in DATASETS:
        group=data[data.dataset==dataset]
        rank=group.groupby(['model','method']).raw_p.rank(method='average')
        order=group.assign(r=rank).groupby('node_index').r.mean().sort_values(kind='stable').index
        names=group[['node_index','node','known_hub']].drop_duplicates().set_index('node_index').loc[order]
        n=len(names)
        fig,axes=plt.subplots(3,2,figsize=(12,10),constrained_layout=True)
        heat,haxes=plt.subplots(1,3,figsize=(14,8),constrained_layout=True)
        corrfig,caxes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
        vmax=-np.log10(group.raw_p.min())
        for row,model in enumerate(MODELS):
            selected=group[group.model==model]
            p=selected.pivot(index='node_index',columns='method',values='raw_p').loc[order,methods]
            sig=selected.pivot(index='node_index',columns='method',values='significant').loc[order,methods].to_numpy(bool)
            assert p.shape==(n,6) and np.isfinite(p.to_numpy()).all()
            maximum=0
            for j,label in enumerate(labels):
                x=np.sort(p.iloc[:,j]);y=np.arange(1,n+1)/n
                maximum=max(maximum,float(np.mean(x<=.1)))
                for ax in axes[row]:
                    ax.step(np.r_[0,x],np.r_[0,y],where='post',label=label,color=f'C{j}',lw=1.8 if j==5 else 1.2)
            for ax in axes[row]:
                ax.axvline(.01/n,color='black',ls=':',label='Bonferroni threshold')
                ax.axvline(.01,color='gray',ls='--',label='p = 0.01')
                ref=np.geomspace(1e-9,1,200)
                ax.plot(ref,ref,':',color='gray',label='Uniform reference')
                ax.set(title=model,xlabel='Raw p-value',ylabel='Fraction of nodes',ylim=(0,1))
            axes[row,0].set_xlim(0,1)
            axes[row,1].set_xscale('log')
            axes[row,1].set_xlim(min(p.min().min(),.01/n)*.7,.1)
            axes[row,1].set_ylim(0,min(1,max(.1,maximum*1.1)))
            ax=haxes[row]
            im=ax.imshow(-np.log10(p),aspect='auto',cmap='viridis',vmin=0,vmax=vmax,interpolation='nearest')
            yy,xx=np.where(sig);ax.scatter(xx,yy,marker='x',s=10 if n<=70 else 4,color='red',linewidths=.6)
            ax.axvline(4.5,color='white',lw=1)
            ticks=np.arange(n) if n<=70 else np.unique(np.linspace(0,n-1,24).astype(int))
            ticklabels=[str(names.iloc[i].node)+(' *' if pd.notna(names.iloc[i].known_hub) and bool(names.iloc[i].known_hub) else '') for i in ticks]
            ax.set(title=model,xticks=range(6),xticklabels=labels,yticks=ticks,yticklabels=ticklabels,ylabel='Node (* known hub)')
            ax.tick_params(axis='y',labelsize=6)
            ax.tick_params(axis='x',labelrotation=65,labelsize=8)
            corr=p.corr(method='spearman')
            ax=caxes[row];cm=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm')
            ax.set(title=model,xticks=range(6),xticklabels=labels,yticks=range(6),yticklabels=labels)
            ax.tick_params(axis='x',labelrotation=65,labelsize=7)
            ax.tick_params(axis='y',labelsize=7)
            for i in range(6):
                for j in range(6):
                    value=corr.iloc[i,j]
                    ax.text(j,i,f'{value:.2f}' if pd.notna(value) else 'NA',ha='center',va='center',fontsize=7)
                    records.append(dict(dataset=dataset,model=model,metric_a=methods[i],metric_b=methods[j],spearman=value))
        axes[0,0].legend(fontsize=7)
        fig.suptitle(f'{dataset}: single metrics and CRITIC–Stouffer')
        heat.suptitle(f'{dataset}: all {n} nodes, shared ordering; red x = significant')
        heat.colorbar(im,ax=haxes,label='-log10(raw p)',shrink=.75,fraction=.025)
        corrfig.suptitle(f'{dataset}: Spearman correlation of target-node p-values')
        corrfig.colorbar(cm,ax=caxes,label='Spearman rho',shrink=.8,fraction=.025)
        for figure,kind in [(fig,'distribution'),(heat,'nodes'),(corrfig,'correlation')]:
            figure.savefig(args.output/f'{dataset}_{kind}.png',dpi=300,bbox_inches='tight')
            plt.close(figure)
        print(dataset,'complete',flush=True)
    pd.DataFrame(records).to_csv(args.output/'correlations.csv',index=False)
    count=summary.pivot(index=['dataset','model'],columns='method',values='reported_nodes').reindex(columns=methods)
    count.to_csv(args.output/'significant_counts.csv')
    lines=['# Single metrics and CRITIC–Stouffer comparison','',
           'Source: '+str(args.input.resolve()),
           'Five single metrics and CRITIC–Stouffer use the SAME A reference samples. Old single-metric plots used different random seeds; counts can differ slightly.',
           'Fusion p-values use independent B calibration, including per-graph CRITIC re-estimation. Raw p-values are displayed; significance is N*p < 0.01.',
           'All nodes are included; larger networks use sparse axis labels. Ordering is mean p rank across the six methods and three models.',
           'Known hub labels apply to planted simulation hubs and the 11 literature rich-club neurons only.',
           'Other fusion methods are excluded. Null distributions are different quantities for single centralities and fusion scores and are not mixed on one score axis.',
           '', '| Dataset | Model | DC | PR | BC | CC | GPG | CRITIC Stouffer |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for key,r in count.iterrows():lines.append('| '+' | '.join([*key,*[str(int(x)) for x in r]])+' |')
    (args.output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
