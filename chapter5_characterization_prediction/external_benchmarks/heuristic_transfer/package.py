#!/usr/bin/env python3
"""Compact, lossless publication snapshots; original data and caches untouched."""
import gzip,json,shutil,platform,importlib.metadata as md
from pathlib import Path
from collect import HERE,WORK,BENCH,digest,write
from evaluate import OLD

def run():
    out=HERE/'results';out.mkdir(exist_ok=False)
    receipts={}
    def copy(source,target,compress=False):
        target=out/target;target.parent.mkdir(parents=True,exist_ok=True)
        data=source.read_bytes()
        if compress:
            target=Path(str(target)+'.gz');target.write_bytes(gzip.compress(data,mtime=0))
            assert gzip.decompress(target.read_bytes())==data
        else:target.write_bytes(data)
        receipts[str(target.relative_to(out))]={'source':str(source),'source_sha256':digest(source),'sha256':digest(target)}
    for p in (WORK/'replay_v1').iterdir():
        if p.is_file():copy(p,Path('replay')/p.name,p.suffix=='.jsonl' or p.name=='classifier_inputs.json')
    for filename in ['verification.json','release_review.json','portable_releases.json','github_releases.json',
        'github_contributors.json','github_contributor_status.json','independent_review.json']:
        copy(WORK/filename,Path('context')/filename)
    for filename in ['protocol.json','input_hashes.json','metrics.csv','fit_receipts.json','predictions.csv']:
        copy(WORK/'models_v1'/filename,Path('models')/filename,filename=='predictions.csv')
    selections={}
    for folder in sorted((WORK/'models_v1/folds').iterdir()):
        selections[folder.name]={name:json.loads((folder/name).read_text()) for name in ['selections.json','fit_receipt.json']}
    write(WORK/'model_selections.json',selections);copy(WORK/'model_selections.json','models/model_selections.json',True)
    for lang in ['cpp','java','python']:
        for filename in ['membership.csv','features.parquet']:
            copy(WORK/'models_v1'/lang/filename,Path('models')/lang/filename,filename.endswith('.csv'))
            copy(OLD/(lang+'_current')/filename,Path('original_model_inputs')/lang/filename,filename.endswith('.csv'))
    for b in ['manybugs','defects4j']:copy(BENCH/(b+'_extracted_v3.jsonl'),'original_benchmarks/'+b+'.jsonl',True)
    copy(HERE.parent/'rq4_balanced_evidence/dependency_links.json','context/dependency_links.json')
    http=[json.loads(p.read_text()) for p in sorted((WORK/'http').glob('*.json'))]
    write(WORK/'all_http_receipts.json',http);copy(WORK/'all_http_receipts.json','context/http_receipts.json',True)
    env={'python':platform.python_version(),'packages':{p:md.version(p) for p in ['numpy','pandas','scipy','scikit-learn','requests']}}
    write(out/'environment.json',env)
    write(out/'archive_manifest.json',{'files':receipts,'scripts_sha256':{p.name:digest(p) for p in HERE.glob('*.py')},
        'lossless_gzip':True,'raw_http_cache_local':str(WORK/'http'),
        'warning':'Heuristic labels, not independently established lifecycle truth; source validity warnings persist.'})
    print('Archived',len(receipts),'files;',sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'bytes')

if __name__=='__main__':run()
