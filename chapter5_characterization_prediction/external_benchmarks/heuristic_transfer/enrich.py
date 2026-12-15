#!/usr/bin/env python3
"""Cache public HTML fallback and DSN release/contributor helper results."""
import concurrent.futures as cf,json,re
from urllib.parse import urlencode
from collect import WORK,Cache,REPOS,catalogue,write
import dsn_frozen as dsn

def github_issue_html(body):
    for block in re.findall(r'<script[^>]*type="application/json"[^>]*>(.*?)</script>',body or '',re.S):
        try:data=json.loads(block)
        except ValueError:continue
        for q in (data.get('payload') or {}).get('preloadedQueries',[]):
            issue=((((q.get('result') or {}).get('data') or {}).get('repository') or {}).get('issue') or {})
            if 'body' in issue and 'createdAt' in issue:return issue
    return None

def run():
    cache=Cache(WORK/'http');rows=catalogue();write(WORK/'catalogue.json',rows)
    api_receipts=json.loads((WORK/'issue_receipts.json').read_text())
    fallback=['https://github.com/'+r['url'].split('/repos/',1)[1]
        for r in api_receipts if 'api.github.com/repos/' in r['url'] and r['status']!=200]
    with cf.ThreadPoolExecutor(max_workers=2) as executor:
        receipts=[]
        for i,r in enumerate(executor.map(lambda u:cache.fetch(u,accept='text/html'),fallback),1):
            receipts.append(r)
            if i%40==0:print('GitHub public pages',i,'/',len(fallback),flush=True)
    write(WORK/'github_html_receipts.json',receipts)
    calls=[]
    def gh(url,rot,params=None,**kwargs):
        if params:url+='?'+urlencode(params)
        body,r=cache.data(url)
        calls.append({'url':url,'status':r['status'],'sha256':r.get('sha256')})
        if r['status']!=200:return None,{}
        try:return json.loads(body),{'Link':r.get('link','')}
        except ValueError:return None,{}
    dsn.gh_get_json=gh
    releases={};contributors={};states={}
    github_repos={r['repo_full'] for r in rows if 'github.com/' in r['issue_url'] or 'bugs.python.org/' in r['issue_url']}
    for project,repo in REPOS.items():
        start=len(calls)
        rc={}
        date=dsn.get_first_release_date('https://github.com/'+repo,rc,None,None)
        releases[project]={'repo_full':repo,'dsn_first_release':date.isoformat() if date is not None else None,
            'requests':calls[start:],'complete':bool(calls[start:]) and all(x['status']==200 for x in calls[start:])}
        if repo in github_repos:
            start=len(calls)
            people=dsn.get_contributors_from_remote_repo('https://github.com/'+repo,{},None,None)
            contributors[repo]=sorted(people)
            states[repo]={'attempted':True,'complete':bool(calls[start:]) and all(x['status']==200 for x in calls[start:]),'requests':calls[start:]}
        print('Repository context',project,'release',releases[project]['dsn_first_release'],
            'contributors',len(contributors.get(repo,[])),flush=True)
    write(WORK/'github_releases.json',releases);write(WORK/'github_contributors.json',contributors)
    write(WORK/'github_contributor_status.json',states)

if __name__=='__main__':run()
