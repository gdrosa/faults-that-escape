#!/usr/bin/env python3
"""Frozen DSN decisions, complete ID-preserving overlays and balanced exports."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
import dsn_frozen as dsn
from adapt import parse
from collect import HERE,WORK,BENCH,Cache,digest,endpoint,write

SOURCE_SHA='576bfb553c0ee86d5bdfaea75234281b9b52dcc68ddafa199f5bc471fb2d4dc1'

def stamp(x):return pd.to_datetime(x,utc=True,errors='coerce') if x else None

def decision(item,meta,release,contributors):
    """Replay exactly the decision function AND the no-issue override."""
    row={**meta,'Url':'https://github.com/'+item['repo_full'],
        'repo_full':item['repo_full'],'commit':item['fixed_commit']}
    for k in ['issue_created_at','issue_milestone_due_on']:row[k]=stamp(row.get(k))
    cd=stamp(item.get('commit_date'));fr=stamp(release)
    if pd.isna(cd):cd=None
    if pd.isna(fr):fr=None
    old_release,old_commit,old_contrib=dsn.get_first_release_date,dsn.get_commit_date,dsn.get_contributors_from_remote_repo
    try:
        dsn.get_first_release_date=lambda *a,**kw:fr
        dsn.get_commit_date=lambda *a,**kw:cd
        dsn.get_contributors_from_remote_repo=lambda *a,**kw:set(contributors)
        label,reason=dsn.classify_bug(row,{'release':{},'contributors':{item['repo_full']:contributors}},None,None)
        if not item['issue_url']:
            if cd is not None and (fr is None or cd<fr):
                return 'pre-release','Fallback: commit before first release'
            return 'unknown','No issue found; commit ≥ first release or date unknown'
        return label,reason
    finally:
        dsn.get_first_release_date,dsn.get_commit_date,dsn.get_contributors_from_remote_repo=old_release,old_commit,old_contrib

def portable_release(item,meta,github,historical):
    # The same helper is consulted for issue date and commit fallback. An upper
    # bound must never become a false 'before first release' proof for either.
    anchors=[stamp(v) for v in [meta.get('issue_created_at'),item.get('commit_date')] if v]
    anchors=[v for v in anchors if pd.notna(v)]
    anchor=min(anchors) if anchors else None
    info=historical.get(item['project'],{})
    date=info.get('date');kind=info.get('kind')
    if kind=='first_stable' and date:
        if any(v.date()==stamp(date).date() for v in anchors):return None,'release_same_day_time_unresolved'
        return date,'verified_first_stable'
    if date and pd.notna(anchor) and anchor.date()>stamp(date).date():return date,'historical_upper_bound_sufficient'
    # A GitHub release is also merely an upper bound, not the first publication.
    if github and pd.notna(anchor) and anchor>=stamp(github):return github,'github_upper_bound_sufficient'
    return None,'first_release_unresolved'

def groups(frame):
    parent={x:x for x in frame.row_id}
    def find(x):
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(ids):
        for x in ids[1:]:
            a,b=find(ids[0]),find(x)
            if a!=b:parent[max(a,b)]=min(a,b)
    for col in ['event_key','report_key','code_key']:
        for key,g in frame[frame[col].ne('')].groupby(col):union(g.row_id.tolist())
    links=json.loads((HERE.parent/'rq4_balanced_evidence/dependency_links.json').read_text())['links']
    for link in links:
        ids=[x for x in link['row_ids'] if x in parent]
        if ids:union(ids)
    return frame.row_id.map(lambda x:find(x))

def balance(frame):
    """Maximum retained observations, 40--60%, whole dependency groups only."""
    if frame.empty or frame.label.nunique()<2:return frame.iloc[:0].copy()
    g=frame.groupby('dependency_group').label.agg(['size','sum']).sort_index()
    pos=g['sum'].to_numpy();neg=(g['size']-g['sum']).to_numpy()
    ties=np.array([int(hashlib.sha256(k.encode()).hexdigest()[:8],16)/2**32 for k in g.index])
    result=milp(-g['size'].to_numpy()+ties*1e-6,integrality=np.ones(len(g)),bounds=Bounds(0,1),
        constraints=LinearConstraint(np.array([pos-1.5*neg,neg-1.5*pos,pos,neg]),
            [-np.inf,-np.inf,1,1],[0,0,np.inf,np.inf]),options={'time_limit':20})
    if not result.success:raise ValueError('Whole-group balance infeasible: '+result.message)
    selected=set(g.index[result.x>.5]);out=frame[frame.dependency_group.isin(selected)].copy()
    assert .4<=out.label.mean()<=.6
    return out

def run(output):
    assert digest(HERE/'dsn_frozen.py')==SOURCE_SHA
    output.mkdir(parents=True,exist_ok=False)
    cache=Cache(WORK/'http');items=json.loads((WORK/'catalogue.json').read_text())
    releases=json.loads((WORK/'github_releases.json').read_text())
    contributors=json.loads((WORK/'github_contributors.json').read_text())
    contributor_status=json.loads((WORK/'github_contributor_status.json').read_text())
    historical=json.loads((WORK/'portable_releases.json').read_text())
    records=[];inputs=[]
    for item in items:
        url=endpoint(item['issue_url']);body,receipt=cache.data(url) if url else (None,{})
        if url.startswith('https://api.github.com/repos/') and receipt.get('status')!=200:
            url='https://github.com/'+url.split('/repos/',1)[1];body,receipt=cache.data(url,accept='text/html')
        try:meta=parse(url,body)
        except (ValueError,KeyError,TypeError) as e:
            from adapt import empty
            meta=empty();meta['parse_error']=type(e).__name__
        github=releases.get(item['project'],{}).get('dsn_first_release')
        portable,resolution=portable_release(item,meta,github,historical)
        people=contributors.get(item['repo_full'],[])
        original=decision(item,meta,github,people);adapted=decision(item,meta,portable,people)
        contributor_complete=contributor_status.get(item['repo_full'],{}).get('complete',False)
        identity_unsupported=(adapted[1] in {'Non-contributor author with bug/defect label','Author fallback: external reporter'} and not contributor_complete)
        inputs.append({**item,**meta,'metadata_url':url,'metadata_sha256':receipt.get('sha256'),
            'github_release':github,'portable_release':portable,'release_resolution':resolution,
            'contributor_complete':contributor_complete})
        missing_default=('unknown first release' in adapted[1] or adapted[1]=='Final default: pre-release'
            or (adapted[1]=='Fallback: commit before first release' and not portable))
        # A failed HTTP request is not report evidence. Keep its literal DSN
        # candidate, but do not promote its date/default fallback to a target.
        date_supported=(not item['issue_url'] and resolution=='verified_first_stable'
            and adapted[0]=='pre-release' and bool(item.get('commit_date')))
        usable=adapted[0] in {'pre-release','post-release'} and not missing_default and not identity_unsupported and (meta['metadata_available'] or date_supported)
        records.append({**item,'metadata_url':url,'metadata_available':meta['metadata_available'],
            'adapter':meta['adapter'],'foreign_author_present':meta['foreign_author_present'],
            'github_label':original[0],'github_reason':original[1],
            'portable_label':adapted[0],'portable_reason':adapted[1],
            'release_resolution':resolution,'portable_release':portable,
            'missing_information_default':missing_default,'contributor_complete':contributor_complete,
            'identity_unsupported':identity_unsupported,'usable':usable,
            'label':int(adapted[0]=='post-release') if usable else None})
    write(output/'classifier_inputs.json',inputs)
    f=pd.DataFrame(records);assert len(f)==1018 and f.row_id.is_unique
    f['event_key']=f.benchmark+':'+f.project+':'+f.fixed_commit
    f['report_key']=f.metadata_url
    f['code_key']=''
    for lang,b in [('cpp','manybugs'),('java','defects4j')]:
        q=Path('/home/giuseppe/characterization/repro_outputs/rq4_representation_20260907/data_v3')/lang/'external.parquet'
        code=pd.read_parquet(q,columns=['row_id','code_hash']).set_index('row_id').code_hash
        mask=f.row_id.isin(code.index);f.loc[mask,'code_key']=lang+':'+f.loc[mask,'row_id'].map(code)
    f['dependency_group']=groups(f)
    f.to_csv(output/'catalogue_overlay.csv',index=False)
    f[f.has_metrics].to_csv(output/'metric_overlay.csv',index=False)
    summary=[];exports={}
    for benchmark in ['manybugs','defects4j']:
        for scope in ['catalogue','metrics']:
            cohort=f[f.benchmark.eq(benchmark)&(True if scope=='catalogue' else f.has_metrics)]
            usable=cohort[cohort.usable].copy();usable['label']=usable.label.astype(int)
            balanced=balance(usable)
            for view,s in [('full',usable),('balanced',balanced)]:
                name=benchmark+'_'+scope+'_'+view
                s.to_csv(output/(name+'.csv'),index=False)
                summary.append(dict(benchmark=benchmark,scope=scope,view=view,total_available=len(cohort),
                    rows=len(s),negative=int(s.label.eq(0).sum()),positive=int(s.label.eq(1).sum()),
                    groups=s.dependency_group.nunique(),projects=s.project.nunique(),
                    metadata_available=int(cohort.metadata_available.sum()),unusable=len(cohort)-len(usable)))
                if scope=='metrics':
                    raw={r['row_id']:r for r in map(json.loads,(BENCH/(benchmark+'_extracted_v3.jsonl')).read_text().splitlines())}
                    with (output/(name+'.jsonl')).open('x') as stream:
                        for r in s.sort_values('row_id').to_dict('records'):
                            row={**raw[r['row_id']],'bug_label':r['label']}
                            assert {k:v for k,v in row.items() if k!='bug_label'}=={k:v for k,v in raw[r['row_id']].items() if k!='bug_label'}
                            stream.write(json.dumps(row,allow_nan=False)+'\n')
    pd.DataFrame(summary).to_csv(output/'summary.csv',index=False)
    reviewed=pd.read_csv(HERE.parent/'rq4_balanced_evidence/results/full_verified_labels.csv')
    comp=reviewed[['row_id','verified_label']].merge(f,on='row_id',validate='one_to_one')
    comp['agreement']=comp.portable_label.eq(comp.verified_label.map({'non_residual':'pre-release','residual':'post-release'}))
    comp.to_csv(output/'manual_diagnostic.csv',index=False)
    files=[HERE/'dsn_frozen.py',HERE/'protocol.md',HERE/'adapt.py',HERE/'collect.py',HERE/'enrich.py',Path(__file__),
        WORK/'catalogue.json',WORK/'github_releases.json',WORK/'github_contributors.json',WORK/'github_contributor_status.json',WORK/'portable_releases.json',
        BENCH/'manybugs_extracted_v3.jsonl',BENCH/'defects4j_extracted_v3.jsonl']
    write(output/'manifest.json',{'input_sha256':{str(p):digest(p) for p in files},
        'output_sha256':{p.name:digest(p) for p in output.iterdir() if p.is_file()},
        'originals_modified':False,'source_extractions':0,'model_fits':0,'all_catalogue_rows_preserved':True,
        'historical_bugsinpy_changed':False,'warning':'Heuristic labels; no claim of manually established lifecycle truth.'})
    print(pd.DataFrame(summary).to_string(index=False))
    print('Manual diagnostic (targeted sample)',comp.groupby('benchmark').agreement.agg(['count','sum']).to_dict())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
