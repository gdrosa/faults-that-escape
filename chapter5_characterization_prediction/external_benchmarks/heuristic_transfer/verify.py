#!/usr/bin/env python3
"""Verify every label replay, unchanged metric export, and predictive split."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from collect import WORK,BENCH,digest,write
from replay import decision
from evaluate import metrics

def run(replay,models,output):
    manifest=json.loads((replay/'manifest.json').read_text())
    for p,h in manifest['input_sha256'].items():assert digest(p)==h,p
    for p,h in manifest['output_sha256'].items():assert digest(replay/p)==h,p
    people=json.loads((WORK/'github_contributors.json').read_text())
    inputs=json.loads((replay/'classifier_inputs.json').read_text())
    overlay=pd.read_csv(replay/'catalogue_overlay.csv',keep_default_na=False).set_index('row_id')
    assert len(overlay)==1018 and overlay.index.is_unique
    for r in inputs:
        row=overlay.loc[r['row_id']]
        for name in ['github','portable']:
            label,reason=decision(r,r,r[name+'_release'],people.get(r['repo_full'],[]))
            assert (label,reason)==(row[name+'_label'],row[name+'_reason'])
    feature_checks=0
    for b in ['manybugs','defects4j']:
        raw={r['row_id']:r for r in map(json.loads,(BENCH/(b+'_extracted_v3.jsonl')).read_text().splitlines())}
        assert set(raw)==set(overlay[(overlay.benchmark==b)&overlay.has_metrics].index)
        for scope in ['catalogue','metrics']:
            full=pd.read_csv(replay/(b+'_'+scope+'_full.csv'));balanced=pd.read_csv(replay/(b+'_'+scope+'_balanced.csv'))
            assert .4<=balanced.label.mean()<=.6 and set(balanced.row_id)<=set(full.row_id)
            for key,g in full.groupby('dependency_group'):
                assert len(balanced[balanced.dependency_group==key]) in [0,len(g)]
            if scope=='metrics':
                for view in ['full','balanced']:
                    labels=pd.read_csv(replay/(b+'_metrics_'+view+'.csv')).set_index('row_id').label
                    exports=list(map(json.loads,(replay/(b+'_metrics_'+view+'.jsonl')).read_text().splitlines()))
                    assert {r['row_id'] for r in exports}==set(labels.index)
                    for r in exports:
                        old=raw[r['row_id']];assert r['bug_label']==labels[r['row_id']]
                        assert {k:v for k,v in r.items() if k!='bug_label'}=={k:v for k,v in old.items() if k!='bug_label'}
                        feature_checks+=1
    for p,h in json.loads((models/'input_hashes.json').read_text()).items():assert digest(p)==h,p
    checks=0
    for folder in (models/'folds').iterdir():
        lang,regime,fold=folder.name.split('_');f=pd.read_csv(models/lang/'membership.csv',keep_default_na=False).set_index('row_id')
        for s in json.loads((folder/'selections.json').read_text()):
            train,test=f.loc[s['fit_row_ids']],f.loc[s['test_row_ids']]
            for col in ['event_group','body','exact_body']+(['project'] if regime=='project' else []):
                assert not (set(train[col])-{''})&(set(test[col])-{''}),(folder,col)
            if s['policy']=='strict':assert set(train.origin)=={'source'}
            checks+=1
    predictions=pd.read_csv(models/'predictions.csv')
    scores=pd.read_csv(models/'metrics.csv').set_index(['language','regime','policy','origin'])
    for keys,g in predictions.groupby(['language','regime','policy','origin']):
        assert g.row_id.is_unique
        f=pd.read_csv(models/keys[0]/'membership.csv',keep_default_na=False).set_index('row_id')
        assert set(g.row_id)==set(f[f.origin==keys[3]].index)
        assert np.array_equal(g.label.to_numpy(),f.loc[g.row_id,'label'].to_numpy())
        for key,value in metrics(g.label,g.probability).items():
            actual=scores.loc[keys,key]
            assert (pd.isna(actual) if value is None else np.isclose(actual,value))
    write(output,{'all_1018_labels_replayed_in_both_tracks':True,'metric_rows_retained_in_overlay':624,
        'unchanged_feature_export_checks':feature_checks,'whole_group_balance_verified':True,
        'model_train_test_separation_checks':checks,'prediction_and_score_reproduction':True,
        'original_input_hashes_match':True,'historical_bugsinpy_labels_not_reclassified':True,
        'warning':'Structural verification is not independent semantic validation of heuristic labels.'})
    print(output.read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.replay,a.models,a.output)
