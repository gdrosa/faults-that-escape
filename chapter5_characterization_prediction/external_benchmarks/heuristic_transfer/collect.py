#!/usr/bin/env python3
"""Read-only public metadata collection; no source/function extraction or secrets."""
from __future__ import annotations
import argparse, concurrent.futures as cf, hashlib, json, re, subprocess, os
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
import pandas as pd

HERE=Path(__file__).resolve().parent
BENCH=Path('/home/giuseppe/characterization/ood_benchmarks')
WORK=Path('/home/giuseppe/characterization/repro_outputs/rq4_heuristic_benchmarks_20260908')
REPOS={'Cli':'apache/commons-cli','Codec':'apache/commons-codec',
 'Collections':'apache/commons-collections','Compress':'apache/commons-compress',
 'Csv':'apache/commons-csv','JxPath':'apache/commons-jxpath','Lang':'apache/commons-lang',
 'Math':'apache/commons-math','Closure':'google/closure-compiler','Gson':'google/gson',
 'JacksonCore':'FasterXML/jackson-core','JacksonDatabind':'FasterXML/jackson-databind',
 'JacksonXml':'FasterXML/jackson-dataformat-xml','Jsoup':'jhy/jsoup',
 'Mockito':'mockito/mockito','Time':'JodaOrg/joda-time','Chart':'jfree/jfreechart',
 'php':'php/php-src','gzip':'Distrotech/gzip','libtiff':'vadz/libtiff',
 'python':'python/cpython','gmp':'gmp-mirror/gmp','lighttpd':'lighttpd/lighttpd1.4',
 'valgrind':'tklengyel/valgrind','wireshark':'wireshark/wireshark','fbc':'freebasic/fbc'}

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def catalogue():
    raw={}
    for b in ['manybugs','defects4j']:
        for r in map(json.loads,(BENCH/(b+'_extracted_v3.jsonl')).read_text().splitlines()):
            assert r['row_id'] not in raw
            raw[r['row_id']]=r
    inventory=pd.read_csv(HERE.parent/'rq4_specificity/results/label_audit/external_label_inventory.csv').fillna('').set_index('row_id')
    rows=[]
    for f in sorted((BENCH/'defects4j/commit_db').glob('*.csv')):
        for bid,buggy,fixed,issue,url in pd.read_csv(f,header=None,dtype=str).fillna('').itertuples(index=False,name=None):
            rows.append(dict(row_id=f'defects4j-{f.stem}-{bid}',benchmark='defects4j',project=f.stem,
                bug_id=bid,buggy_commit=buggy,fixed_commit=fixed,issue_url=url))
    for r in pd.read_csv(BENCH/'manybugs/bug-data.csv',dtype=str).fillna('').to_dict('records'):
        project=r['program'];bid=r['scenario name']
        urls=re.findall(r'https?://[^\s<>]+',r['Bug management links'])
        rows.append(dict(row_id=f'manybugs-{project}-{bid}',benchmark='manybugs',project=project,
            bug_id=bid,buggy_commit=r['bug revision'],fixed_commit=r['fix revision'],
            issue_url=urls[0] if urls else '',additional_link_count=max(0,len(urls)-1)))
    assert len(rows)==1018 and len({r['row_id'] for r in rows})==1018
    assert set(raw)<=set(r['row_id'] for r in rows)
    for r in rows:
        r['has_metrics']=r['row_id'] in raw
        r['repo_full']=REPOS[r['project']]
        if r['has_metrics']:
            for k in ['buggy_commit','fixed_commit']:r[k]=raw[r['row_id']][k]
            r['issue_url']=inventory.loc[r['row_id'],'issue_url']
        r['commit_date']=None
        repo=BENCH/r['benchmark']/'repos'/r['project']
        if repo.is_dir() and re.fullmatch('[0-9a-f]{7,40}',r['fixed_commit']):
            result=subprocess.run(['git','-c','remote.origin.promisor=false','-C',str(repo),
                'show','-s','--format=%aI',r['fixed_commit']],capture_output=True,text=True,
                env={**os.environ,'GIT_NO_LAZY_FETCH':'1','GIT_TERMINAL_PROMPT':'0'},timeout=10)
            if result.returncode==0:r['commit_date']=result.stdout.strip()
    return rows

def endpoint(url):
    # Existing inventory can contain several whitespace-separated report URLs.
    # DSN chooses the first report; do not pass a multi-URL string to HTTP.
    url=url.split()[0] if url else ''
    if 'issues.apache.org/jira/browse/' in url:
        return 'https://issues.apache.org/jira/rest/api/2/issue/'+url.rstrip('/').split('/')[-1]+'?fields=description,labels,created,reporter,issuetype,versions,fixVersions'
    m=re.search(r'github.com/([^/]+/[^/]+)/(?:issues|pull)/(\d+)',url)
    if m:return 'https://api.github.com/repos/'+m[1]+'/issues/'+m[2]
    if 'sourceforge.net/p/' in url:return url.replace('http://','https://').replace('sourceforge.net/p/','sourceforge.net/rest/p/')
    return url.replace('http://bugs.php.net/','https://bugs.php.net/').replace('http://www.mail-archive.com/','https://www.mail-archive.com/')

class Cache:
    def __init__(self,root):self.root=root;root.mkdir(parents=True,exist_ok=True)
    def fetch(self,url,retry=False,accept=None):
        identity=url+('\nAccept:'+accept if accept else '')
        key=hashlib.sha256(identity.encode()).hexdigest();receipt=self.root/(key+'.json');body=self.root/(key+'.body')
        if receipt.exists():
            r=json.loads(receipt.read_text())
            if r['status']==200:assert digest(body)==r['sha256']
            if r['status']==200 or not retry:return r
        r={'url':url,'accept':accept or 'application/json, text/html','fetched_at':datetime.now(timezone.utc).isoformat()}
        try:
            with urlopen(Request(url,headers={'User-Agent':'Thesis-DSN-replay/1.0','Accept':r['accept']}),timeout=18) as response:
                data=response.read();body.write_bytes(data)
                r.update(status=response.status,final_url=response.url,sha256=digest(body),
                    bytes=len(data),link=response.headers.get('Link',''),cache_file=body.name)
        except Exception as e:r.update(status='unavailable',error=type(e).__name__+': '+str(e)[:160])
        write(receipt,r);return r
    def data(self,url,accept=None):
        r=self.fetch(url,accept=accept)
        return ((self.root/r['cache_file']).read_text(errors='replace') if r['status']==200 else None),r

def run():
    WORK.mkdir(parents=True,exist_ok=True);rows=catalogue();write(WORK/'catalogue.json',rows)
    cache=Cache(WORK/'http');urls=sorted({endpoint(r['issue_url']) for r in rows if r['issue_url']})
    with cf.ThreadPoolExecutor(max_workers=6) as executor:
        receipts=[]
        for i,r in enumerate(executor.map(cache.fetch,urls),1):
            receipts.append(r)
            if i%50==0:print('Reports fetched',i,'/',len(urls),flush=True)
    write(WORK/'issue_receipts.json',receipts)
    print(json.dumps({'catalogue':len(rows),'metric_rows':sum(r['has_metrics'] for r in rows),
        'unique_reports':len(urls),'available':sum(r['status']==200 for r in receipts)}),flush=True)

if __name__=='__main__':run()
