"""Spearman correlations of aligned pooled null-node centrality scores."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_pvalue_comparison import METRICS, LABELS, MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_results/pvalue_comparison'))
    args = parser.parse_args()
    fig, axes = plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    records, metadata = [], {}
    for row, name in enumerate(['dolphins','karate']):
        source = args.root/f'{name}_null_scores.npz'
        metadata[name] = json.loads((args.root/f'{name}_null_settings.json').read_text())
        with np.load(source) as arrays:
            for col, model in enumerate(MODELS):
                blocks = [arrays[model+'_'+m] for m in METRICS]
                shape = blocks[0].shape
                if len(shape)!=2 or shape[0]!=metadata[name]['reference_graphs'] or any(b.shape!=shape or not np.isfinite(b).all() for b in blocks):
                    raise ValueError(f'{name}/{model}: incompatible reference arrays')
                # Keep (null graph index, node index) aligned across all metrics.
                scores = pd.DataFrame({m:b.ravel() for m,b in zip(METRICS,blocks)})
                corr = scores.corr(method='spearman')
                ax = axes[row,col]
                im = ax.imshow(np.ma.masked_invalid(corr.to_numpy()),vmin=-1,vmax=1,cmap='coolwarm')
                ax.set(title=f'{name} / {model}\n{shape[0]} graphs x {shape[1]} nodes',
                       xticks=range(5),xticklabels=LABELS,yticks=range(5),yticklabels=LABELS)
                ax.tick_params(axis='x',labelsize=8)
                for i,a in enumerate(METRICS):
                    for j,b in enumerate(METRICS):
                        value=corr.iloc[i,j]
                        ax.text(j,i,f'{value:.2f}' if pd.notna(value) else 'NA',ha='center',va='center',fontsize=9)
                        records.append(dict(graph=name,null_model=model,metric_a=a,metric_b=b,
                                            null_graphs=shape[0],nodes_per_graph=shape[1],pooled_nodes=len(scores),spearman=value))
    fig.colorbar(im,ax=axes,label='Spearman rho',shrink=.8,fraction=.025,pad=.02)
    fig.suptitle('Centrality correlations under null models\nAligned scores pooled across null graphs and nodes',fontsize=14)
    output=args.root/'dolphins_karate_null_correlations.png'
    fig.savefig(output,dpi=300,bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(records).to_csv(args.root/'null_correlations.csv',index=False)
    (args.root/'null_correlations_settings.json').write_text(json.dumps({
        'method':'Spearman; average ranks for ties; constant columns NA',
        'pooling':'Align graph and node indices across metrics, then flatten all null graphs and nodes. Not an average of per-graph correlations.',
        'interpretation':'Descriptive dependence of null scores; pooled observations are dependent. No correlation significance test is performed.',
        'source_metadata':metadata},indent=2),encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
