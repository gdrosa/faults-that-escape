#!/usr/bin/env python3
"""Recover before-fix methods from the new cases' public upstream patches."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote

import lizard
import pandas as pd

from expand_release_evidence import HERE, INPUT, OUT, digest, request, write


def decoded_json(data):
    text = data.decode()
    return json.loads(text.split('\n', 1)[1] if text.startswith(")]}'") else text)


def touched_method(start, end, opcodes):
    # difflib offsets are zero-based; method boundaries are one-based.
    for tag, old_start, old_end, _, _ in opcodes:
        if tag in ('replace', 'delete') and max(start, old_start + 1) <= min(end, old_end):
            return True
        if tag == 'insert' and start <= old_start < end:
            return True
    return False


def recover(cve, url):
    github = re.fullmatch(r'https://github\.com/([^/]+/[^/]+)/commit/([0-9a-f]{40})(?:[?#].*)?', url)
    gitiles = re.fullmatch(r'(https://android\.googlesource\.com/platform/(?:frameworks/base|art))/\+/([0-9a-f]{40})(?:[?#].*)?', url)
    if github:
        repo, commit = github.groups()
        commit_url = f'https://api.github.com/repos/{repo}/commits/{commit}'
    else:
        assert gitiles
        repo, commit = gitiles.groups()
        commit_url = f'{repo}/+/{commit}?format=JSON'
    cache = INPUT / 'patch_sources' / cve / commit
    cache.mkdir(parents=True, exist_ok=True)
    commit_path = cache / 'commit.json'
    data = request(commit_url)
    commit_path.write_bytes(data)
    metadata = decoded_json(data)
    if github:
        assert metadata['sha'] == commit and len(metadata['parents']) == 1
        parent = metadata['parents'][0]['sha']
        files = [(x.get('previous_filename', x['filename']), x['filename'], x['status']) for x in metadata['files']]
    else:
        assert metadata['commit'] == commit and len(metadata['parents']) == 1
        parent = metadata['parents'][0]
        files = [(x['old_path'], x['new_path'], x['type']) for x in metadata['tree_diff']]
    functions, receipts = [], []
    for old, new, status in files:
        suffix = Path(old).suffix
        if suffix not in ('.c', '.cc', '.cpp', '.cxx', '.h', '.hpp', '.java', '.py') or status not in ('modified', 'modify', 'renamed', 'rename'):
            continue
        if any(part in ('test', 'tests', 'testing') for part in Path(old).parts):
            continue
        if github:
            before_url = f'https://raw.githubusercontent.com/{repo}/{parent}/{quote(old, safe="/")}'
            after_url = f'https://raw.githubusercontent.com/{repo}/{commit}/{quote(new, safe="/")}'
            before, after = request(before_url), request(after_url)
        else:
            import base64
            before_url = f'{repo}/+/{parent}/{quote(old, safe="/")}?format=TEXT'
            after_url = f'{repo}/+/{commit}/{quote(new, safe="/")}?format=TEXT'
            before, after = base64.b64decode(request(before_url)), base64.b64decode(request(after_url))
        key = hashlib.sha256(old.encode()).hexdigest()[:16]
        before_path, after_path = cache / (key + '.before'), cache / (key + '.after')
        before_path.write_bytes(before)
        after_path.write_bytes(after)
        old_lines = before.decode('utf-8').splitlines(keepends=True)
        new_lines = after.decode('utf-8').splitlines(keepends=True)
        opcodes = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes()
        parsed = lizard.analyze_file.analyze_source_code(old, ''.join(old_lines))
        language = 'java' if suffix == '.java' else 'python' if suffix == '.py' else 'cpp'
        count = 0
        for function in parsed.function_list:
            start, end = function.start_line, function.end_line
            if not touched_method(start, end, opcodes):
                continue
            code = ''.join(old_lines[start - 1:end])
            assert code.strip()
            functions.append(dict(cve_id=cve, language=language, project=repo, fixing_commit=commit,
                                  before_commit=parent, filename=old, function_name=function.name,
                                  start_line=start, end_line=end, code=code,
                                  code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                                  ccn=function.cyclomatic_complexity, token_count=function.token_count,
                                  param_count=len(function.parameters), nloc=function.nloc,
                                  source_url_before=before_url, source_url_after=after_url,
                                  source_file_before_sha256=digest(before_path),
                                  source_file_before_local=str(before_path.relative_to(HERE)),
                                  function_source='upstream_patch_parent',
                                  release_evidence_layer='CVE-level version evidence; a before-fix method overlapping the patch is not independently proven to be present in every affected release'))
            count += 1
        receipts.append(dict(cve_id=cve, file=old, before_commit=parent, fixing_commit=commit,
                             before_url=before_url, after_url=after_url, before_sha256=digest(before_path),
                             after_sha256=digest(after_path), recovered_methods=count))
    print('Source recovered:', cve, 'methods', len(functions), flush=True)
    return functions, receipts


def main():
    assert not (HERE / 'source_recovery_protocol.json').exists(), 'Already recovered'
    catalogue = pd.read_csv(OUT / 'zero_day_release_catalogue.csv', keep_default_na=False)
    admitted = set(catalogue.loc[catalogue.release_evidence_confirmed & ~catalogue.dessert, 'cve_id'])
    candidates = set()
    for path in sorted((INPUT / 'nvd_records').glob('*.json')):
        record = json.loads(path.read_text())
        if record['id'] not in admitted:
            continue
        for reference in record.get('references', []):
            url = reference.get('url', '')
            if 'Patch' not in reference.get('tags', []):
                continue
            if re.fullmatch(r'https://github\.com/(?:webmproject/libwebp|v8/v8)/commit/[0-9a-f]{40}', url) or re.fullmatch(r'https://android\.googlesource\.com/platform/(?:frameworks/base|art)/\+/[0-9a-f]{40}', url):
                candidates.add((record['id'], url))
    write(HERE / 'source_recovery_protocol.json', dict(
        created_utc=datetime.now(timezone.utc).isoformat(), selection='All NVD Patch-tagged direct commit links from the new admitted cases to supported public upstream GitHub or Android Gitiles repositories',
        candidates=[dict(cve_id=cve, patch_url=url) for cve, url in sorted(candidates)],
        supported_upstreams=['webmproject/libwebp', 'v8/v8', 'android.googlesource.com/platform/frameworks/base', 'android.googlesource.com/platform/art'],
        extraction='Production source files; full first-parent and fixed source; lizard methods overlapping replacement/deletion lines or interior insertion points',
        interpretation='Recoverable source linked to the CVE fix, not new thesis training labels or a proof of which particular method caused the CVE',
        input_sha256={'script': digest(Path(__file__)), 'catalogue': digest(OUT / 'zero_day_release_catalogue.csv')}))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda item: recover(*item), sorted(candidates)))
    frame = pd.DataFrame([row for methods, _ in results for row in methods])
    frame.drop_duplicates(['cve_id', 'project', 'fixing_commit', 'filename', 'start_line', 'end_line'], inplace=True)
    frame.to_parquet(OUT / 'new_patch_functions.parquet', index=False)
    frame.drop(columns=['code']).to_csv(OUT / 'new_patch_functions.csv', index=False)
    receipts = [row for _, files in results for row in files]
    write(HERE / 'source_recovery_receipt.json', dict(cves=int(frame.cve_id.nunique()), methods=len(frame), files=receipts,
                                                   output_sha256={name: digest(OUT / name) for name in ('new_patch_functions.parquet', 'new_patch_functions.csv')}))
    summary = json.loads((OUT / 'summary.json').read_text())
    summary['new_patch_code_cves'] = int(frame.cve_id.nunique())
    summary['new_patch_functions'] = len(frame)
    summary['new_patch_functions_by_language'] = frame.language.value_counts().to_dict()
    summary['source_recovery_protocol_sha256'] = digest(HERE / 'source_recovery_protocol.json')
    summary['output_sha256'] = {path.name:digest(path) for path in OUT.glob('*') if path.is_file() and path.name != 'summary.json'}
    write(OUT / 'summary.json', summary)
    print('Source-code layer:', len(frame), 'methods for', frame.cve_id.nunique(), 'new CVEs', flush=True)


if __name__ == '__main__':
    main()
