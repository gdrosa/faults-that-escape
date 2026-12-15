#!/usr/bin/env python3
"""Small predeclared nested strict/hybrid experiment on balanced heuristic labels.

No score target or threshold search. Source provenance remains conditional.
"""
from __future__ import annotations
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse,json,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold,GroupKFold
from sklearn.metrics import accuracy_score,recall_score,f1_score,confusion_matrix,roc_auc_score
from threadpoolctl import threadpool_limits
from collect import WORK,HERE,digest,write

OLD=Path('/home/giuseppe/characterization/repro_outputs/rq4_ood_hybrid_20260908/strict_hybrid')
SEED=20260908
CANDIDATES=['source_full','source_no_age','joint1_no_age','joint4_no_age','target_no_age']
AGE=['feature_process_age_days','feature_method_age_days_to_reference','feature_process_age_fraction']
FOUR=['accuracy','recall','f1','specificity']

def metrics(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p);pred=(p>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y),negative=int((y==0).sum()),positive=int((y==1).sum()),
        accuracy=float(accuracy_score(y,pred)),recall=float(tp/(tp+fn)) if tp+fn else None,
        f1=float(f1_score(y,pred,zero_division=0)),specificity=float(tn/(tn+fp)) if tn+fp else None,
        roc_auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def connected(frame,columns):
    parent={x:x for x in frame.row_id}
    def find(x):
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    for column in columns:
        for key,g in frame[frame[column].ne('')].groupby(column):
            ids=g.row_id.tolist()
            for x in ids[1:]:
                a,b=find(ids[0]),find(x)
                if a!=b:parent[max(a,b)]=min(a,b)
    return frame.row_id.map(find).to_numpy()

def prepare(lang,replay,out):
    source=OLD/(lang+'_current');frame=pd.read_csv(source/'membership.csv',keep_default_na=False)
    x=pd.read_parquet(source/'features.parquet');assert len(frame)==len(x)
    frame['dependency_group']=''
    if lang!='python':
        b='manybugs' if lang=='cpp' else 'defects4j'
        labels=pd.read_csv(replay/(b+'_metrics_balanced.csv')).set_index('row_id')
        labels.index='target:'+labels.index
        keep=frame.origin.eq('source')|frame.row_id.isin(labels.index)
        frame=frame[keep].copy();x=x[keep].copy()
        target=frame.origin.eq('target');ids=frame.loc[target,'row_id']
        frame.loc[target,'label']=ids.map(labels.label).to_numpy()
        frame.loc[target,'dependency_group']=ids.map(labels.dependency_group).to_numpy()
    frame=frame.reset_index(drop=True);x=x.reset_index(drop=True)
    frame['event_group']=connected(frame,['event','body','exact_body','dependency_group'])
    frame['project_group']=connected(frame,['project','event','body','exact_body','dependency_group'])
    folder=out/lang;folder.mkdir()
    frame.to_csv(folder/'membership.csv',index=False);x.to_parquet(folder/'features.parquet',index=False)
    target=frame.origin.eq('target');source_mask=~target
    for col in ['event','body','exact_body']:
        assert not (set(frame.loc[target,col])-{''})&(set(frame.loc[source_mask,col])-{''})
    return frame

def fit_predict(frame,x,fit,test,name):
    mode=name.split('_')[0];fit=np.asarray(fit,dtype=int)
    s=fit[frame.origin.iloc[fit].eq('source')];t=fit[frame.origin.iloc[fit].eq('target')]
    if mode=='source':indices=s;weights=np.ones(len(s))
    elif mode=='target':indices=t;weights=np.ones(len(t))
    else:
        indices=np.r_[s,t];mass=int(mode[-1]);weights=np.r_[np.ones(len(s)),np.full(len(t),mass*len(s)/max(1,len(t)))]
    if not len(indices):raise ValueError('empty_fit')
    weights=weights/weights.mean()
    columns=[c for c in x if (not name.endswith('no_age') or c not in AGE) and x.iloc[indices][c].notna().mean()>=.5]
    imputer=SimpleImputer(strategy='median');z=imputer.fit_transform(x.iloc[indices][columns])
    y=frame.label.iloc[indices].to_numpy()
    model=(DummyClassifier(strategy='prior') if len(set(y))<2 else
        HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=7,min_samples_leaf=10,
            l2_regularization=10,early_stopping=False,random_state=SEED))
    model.fit(z,y,sample_weight=weights);prob=model.predict_proba(imputer.transform(x.iloc[test][columns]))
    return (prob[:,list(model.classes_).index(1)] if 1 in model.classes_ else np.zeros(len(test))),indices

def key(frame,valid,p,hybrid):
    values=[]
    for origin in ['source','target'] if hybrid else ['source']:
        mask=frame.origin.iloc[valid].eq(origin).to_numpy()
        if not mask.any():continue
        m=metrics(frame.label.iloc[valid[mask]],p[mask])
        values.extend(m[k] for k in FOUR if m[k] is not None)
    return min(values),float(np.mean(values))

def run_fold(task):
    out,lang,regime,fold,available,test=task
    with threadpool_limits(limits=1):
        frame=pd.read_csv(out/lang/'membership.csv',keep_default_na=False);x=pd.read_parquet(out/lang/'features.parquet')
        group=frame[regime+'_group'];available=np.asarray(available);test=np.asarray(test)
        assert not set(group.iloc[available])&set(group.iloc[test])
        inner=list(GroupKFold(n_splits=3).split(available,groups=group.iloc[available]))
        cache={};positions={v:i for i,v in enumerate(available)};failures=[];fits=0
        for name in CANDIDATES:
            p=np.full(len(available),np.nan)
            for train_idx,valid_idx in inner:
                train,valid=available[train_idx],available[valid_idx]
                try:prob,actual=fit_predict(frame,x,train,valid,name)
                except ValueError as e:
                    if str(e)!='empty_fit':raise
                    failures.append(name);break
                fits+=1
                assert not set(group.iloc[actual])&set(group.iloc[np.r_[valid,test]])
                p[valid_idx]=prob
            if np.isfinite(p).all():cache[name]=p
        outputs=[];selections=[]
        for policy in ['strict','hybrid']:
            allowed=[n for n in cache if policy=='hybrid' or n.startswith('source')]
            chosen=sorted(allowed,key=lambda n:(*[-v for v in key(frame,available,cache[n],policy=='hybrid')],n))[0]
            p,fit=fit_predict(frame,x,available,test,chosen);fits+=1
            assert not set(group.iloc[fit])&set(group.iloc[test])
            selections.append(dict(policy=policy,candidate=chosen,inner_key=key(frame,available,cache[chosen],policy=='hybrid'),
                source_fit_rows=int(frame.origin.iloc[fit].eq('source').sum()),
                target_fit_rows=int(frame.origin.iloc[fit].eq('target').sum()),fit_row_ids=frame.row_id.iloc[fit].tolist(),
                test_row_ids=frame.row_id.iloc[test].tolist()))
            outputs.append(pd.DataFrame({'row_id':frame.row_id.iloc[test].to_numpy(),'label':frame.label.iloc[test].to_numpy(),
                'origin':frame.origin.iloc[test].to_numpy(),'language':lang,'regime':regime,'fold':fold,'policy':policy,'probability':p}))
        folder=out/'folds'/f'{lang}_{regime}_{fold}';folder.mkdir(parents=True)
        pd.concat(outputs).to_csv(folder/'predictions.csv',index=False)
        write(folder/'selections.json',selections);write(folder/'fit_receipt.json',{'fits':fits,'unavailable_candidates':failures})
        return {'language':lang,'regime':regime,'fold':fold,'fits':fits}

def run(replay,out,jobs):
    out.mkdir(parents=True,exist_ok=False)
    spec={'seed':SEED,'threshold':.5,'candidates':CANDIDATES,'learner':'HistGradientBoostingClassifier',
        'parameters':{'max_iter':200,'max_leaf_nodes':7,'min_samples_leaf':10,'l2_regularization':10,'early_stopping':False},
        'outer_folds':5,'inner_folds':3,'selection':'maximize minimum then mean of accuracy,recall,F1,specificity',
        'strict_selection_labels':'source only','hybrid_selection_labels':'source and outer-training target',
        'python_labels':'unchanged historical BugsInPy','cpp_java_labels':'balanced portable DSN heuristic',
        'warning':'Conditional on heuristic target and inherited source assignments; not independent lifecycle validation.'}
    write(out/'protocol.json',spec)
    tasks=[];inputs={str(Path(__file__)):digest(__file__),str(replay/'manifest.json'):digest(replay/'manifest.json')}
    for lang in ['cpp','java','python']:
        frame=prepare(lang,replay,out)
        for filename in ['membership.csv','features.parquet']:
            path=OLD/(lang+'_current')/filename;inputs[str(path)]=digest(path)
        for regime in ['event','project']:
            outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
            for fold,(available,test) in enumerate(outer.split(frame,frame.origin+frame.label.astype(str),frame[regime+'_group'])):
                tasks.append((out,lang,regime,fold,available,test))
    write(out/'input_hashes.json',inputs)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        receipts=[]
        for future in as_completed([pool.submit(run_fold,t) for t in tasks]):
            r=future.result();receipts.append(r);print('Fold complete',r,flush=True)
    f=pd.concat([pd.read_csv(p) for p in sorted((out/'folds').glob('*/predictions.csv'))],ignore_index=True)
    f.to_csv(out/'predictions.csv',index=False)
    results=[]
    for keys,g in f.groupby(['language','regime','policy','origin']):
        assert g.row_id.is_unique
        results.append(dict(zip(['language','regime','policy','origin'],keys),**metrics(g.label,g.probability)))
    result=pd.DataFrame(results);result.to_csv(out/'metrics.csv',index=False);write(out/'fit_receipts.json',receipts)
    print(result[result.origin.eq('target')].to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--jobs',type=int,default=6)
    a=p.parse_args();run(a.replay,a.output,a.jobs)
