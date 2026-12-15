#!/usr/bin/env python3
"""Tracker field adapters, deliberately independent of predictions and verdicts."""
import html,json,re
from datetime import datetime,timezone

def plain(value):
    return html.unescape(re.sub('<[^>]+>','',value or ''))

def empty():
    return dict(issue_full_body='',issue_labels='',issue_author=None,
        issue_author_assoc=None,issue_created_at=None,issue_milestone_state=None,
        issue_milestone_title='',issue_milestone_due_on=None,
        foreign_author_present=False,metadata_available=False,adapter='unsupported')

def version_labels(version):
    v=version.strip()
    if re.fullmatch(r'\d+\.\d+(?:\.\d+)*',v):return ['affects: '+v]
    # Explicit source qualifiers only; do not manufacture prerelease status.
    labels=[]
    for q in ['snapshot','nightly','canary','alpha','beta','rc','preview','insider']:
        if q in v.lower():labels.append(q)
    if re.search(r'(?:\b|(?<=\d))(?:svn|cvs|git|trunk|head)\b',v,re.I):labels.append('snapshot')
    return labels

def parse(url,body):
    r=empty()
    if not body:return r
    if ('github.com/' in url and 'api.github.com/' not in url) or 'bugs.python.org/' in url:
        from enrich import github_issue_html
        d=github_issue_html(body)
        if not d:return r
        ms=d.get('milestone') or {}
        r.update(adapter='github_html',metadata_available=True,issue_full_body=d.get('body') or '',
            issue_labels=','.join(x['node']['name'].lower() for x in (d.get('labels') or {}).get('edges',[])),
            issue_author=(d.get('author') or {}).get('login'),issue_author_assoc=d.get('authorAssociation'),
            issue_created_at=d['createdAt'],issue_milestone_state=(ms.get('state') or '').lower() or None,
            issue_milestone_title=ms.get('title') or '',issue_milestone_due_on=ms.get('dueOn'),
            github_author_association_unavailable='authorAssociation' not in d)
    elif 'api.github.com/' in url:
        d=json.loads(body)
        if 'created_at' not in d or 'user' not in d:return r
        ms=d.get('milestone') or {}
        r.update(adapter='github',metadata_available=True,issue_full_body=d.get('body') or '',
            issue_labels=','.join(x['name'].lower() for x in d.get('labels',[]) if x.get('name')),
            issue_author=(d.get('user') or {}).get('login'),issue_author_assoc=d.get('author_association'),
            issue_created_at=d['created_at'],issue_milestone_state=ms.get('state'),
            issue_milestone_title=ms.get('title') or '',issue_milestone_due_on=ms.get('due_on'))
    elif 'issues.apache.org/jira/rest/' in url:
        d=json.loads(body);f=d.get('fields',{})
        if 'created' not in f:return r
        labels=list(f.get('labels') or [])
        typ=(f.get('issuetype') or {}).get('name','')
        if typ:labels.append(typ)
        for v in f.get('versions') or []:
            name=v.get('name','');date=v.get('releaseDate')
            if v.get('released') and date and date<f['created'][:10] and re.fullmatch(r'\d+\.\d+(?:\.\d+)*',name):
                labels.append('affects: '+name)
            else:
                # No stable claim from a version released after the report.
                labels.extend(x for x in version_labels(name) if not x.startswith('affects:'))
        r.update(adapter='jira',metadata_available=True,issue_full_body=f.get('description') or '',
            issue_labels=','.join(labels).lower(),issue_created_at=f['created'],
            foreign_author_present=bool(f.get('reporter')),
            reported_versions=f.get('versions') or [])
    elif 'google-code-archive/' in url:
        d=json.loads(body);comments=d.get('comments') or []
        first=next((c for c in comments if c.get('id')==0),None)
        if first is None:return r
        r.update(adapter='google_code',metadata_available=True,issue_full_body=plain(first.get('content','')),
            issue_labels=','.join(d.get('labels') or []).lower(),
            issue_created_at=datetime.fromtimestamp(first['timestamp'],timezone.utc).isoformat(),
            foreign_author_present=first.get('commenterId') is not None)
    elif 'bugs.php.net/' in url:
        report=re.search(r"<pre class=['\"]note['\"]>(.*?)</pre>",body,re.S)
        date=re.search(r'id="submission".*?<td[^>]*>([^<]+)',body,re.S)
        version=re.search(r'id="situation".*?<td[^>]*>(.*?)</td>',body,re.S)
        if not report or not date:return r
        v=plain(version[1]).strip() if version else ''
        r.update(adapter='php',metadata_available=True,issue_full_body=plain(report[1]),
            issue_labels=','.join(version_labels(v)),issue_created_at=date[1].strip().replace(' UTC','+00:00'),
            foreign_author_present=True,reported_version=v)
    elif 'sourceforge.net/rest/' in url:
        d=json.loads(body);t=d.get('ticket') or {}
        if not t.get('created_date'):return r
        r.update(adapter='sourceforge',metadata_available=True,issue_full_body=t.get('description') or '',
            issue_labels=','.join(t.get('labels') or []).lower(),issue_created_at=t['created_date'],
            foreign_author_present=bool(t.get('reported_by')))
    elif 'www.mail-archive.com/' in url:
        report=re.search(r'<pre[^>]*>(.*?)</pre>',body,re.S)
        date=re.search(r'<span class="date"[^>]*>(.*?)</span>',body,re.S)
        if report:
            r.update(adapter='mail_archive',metadata_available=True,issue_full_body=plain(report[1]),
                issue_created_at=plain(date[1]).strip() if date else None,foreign_author_present=True)
    return r
