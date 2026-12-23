"""Match significant yeast_ito nodes to the archived yeast deletion project list."""
import hashlib
import json
from pathlib import Path
import re
import pandas as pd


def main():
    source=Path('reference/giaever2002/Essential_ORFs_20020613.txt')
    essential={}
    for line in source.read_text().splitlines():
        match=re.match(r'^\s*(Y[A-P][LR]\d{3}[CW](?:-[A-Z])?)\s+(.*)',line)
        if match:
            essential[match[1]]=match[2].strip()
    assert len(essential)==1106
    other=Path('reference/giaever2002/Essential_ORFs_recovered.txt').read_text()
    other_ids=set(re.findall(r'^\s*(Y[A-P][LR]\d{3}[CW](?:-[A-Z])?)\s',other,re.M))
    assert set(essential)==other_ids
    data=pd.read_csv('experiment_results/equal_weight_p_fusion_a500_b500_v3/real/node_results.csv',dtype={'node':str})
    data=data[data.graph=='yeast_ito'].copy()
    assert data.groupby('null_model').size().eq(790).all()
    data['in_archived_essential_set']=data.node.isin(essential)
    data['essential_list_names']=data.node.map(essential)
    methods=['degree','pagerank','betweenness','closeness','gpg']
    rows=[];detected=[]
    for model,frame in data.groupby('null_model'):
        masks=[]
        for method in methods:
            mask=frame['p_'+method]<.01/frame.N
            masks.append(mask)
            selected=frame[mask]
            rows.append(dict(model=model,method=method,detected=len(selected),
                             essential_matches=int(selected.in_archived_essential_set.sum()),
                             matched_orfs=';'.join(sorted(selected.loc[selected.in_archived_essential_set,'node']))))
            detected.append(selected.assign(method=method,raw_p=selected['p_'+method]))
        for method,mask in [('union',pd.concat(masks,axis=1).any(axis=1)),('intersection',pd.concat(masks,axis=1).all(axis=1))]:
            selected=frame[mask]
            rows.append(dict(model=model,method=method,detected=len(selected),
                             essential_matches=int(selected.in_archived_essential_set.sum()),
                             matched_orfs=';'.join(sorted(selected.loc[selected.in_archived_essential_set,'node']))))
    root=Path('experiment_results/yeast_ito_essentiality_giaever2002');root.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(root/'summary.csv',index=False)
    pd.concat(detected).to_csv(root/'detected_node_matches.csv',index=False)
    data.to_csv(root/'all_node_annotations.csv',index=False)
    pd.DataFrame({'orf':list(essential),'names':list(essential.values())}).to_csv(root/'archived_essential_set.csv',index=False)
    metadata=dict(paper='10.1038/nature00935',paper_reported_count=1105,
                  archived_list_count=1106,list_internal_update='03.28.02',
                  source_url='https://web.archive.org/web/20020613170057id_/http://www-sequence.stanford.edu/group/yeast_deletion_project/Essential_ORFs.txt',
                  sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  parsing='ORF NAME column only; gene aliases are not extra rows',
                  caveat='Archive and article reported counts differ by 1; results refer to the archived project list, not a verified exact 1105-item original publication set.',
                  unmatched='Not in archived essential list; do not automatically interpret as experimentally confirmed nonessential.',
                  inference='500 reference null graphs per model, N=790, raw p < 0.01/790')
    (root/'provenance.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    lines=['# yeast_ito essentiality overlap','',metadata['caveat'],
           'The March 2002 and March 2003 archived ORF NAME columns contain the same 1106 unique identifiers.',
           'BC-only hub YLR423C is not in this essential list; it appears as a viable homozygous deletion in the original morphology supplement.',
           '', '| Model | Method | Detected | In archived essential list | ORFs |','|---|---|---:|---:|---|']
    for r in rows:lines.append(f'| {r["model"]} | {r["method"]} | {r["detected"]} | {r["essential_matches"]} | {r["matched_orfs"]} |')
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(pd.DataFrame(rows).query('model=="gnm"').to_string(index=False))
    print('Matched names:',{gene:essential[gene] for gene in ['YDR311W','YML064C','YMR047C','YNL189W']})
    print('Network baseline essential count:',int(data[data.null_model=='gnm'].in_archived_essential_set.sum()))


if __name__=='__main__':main()
