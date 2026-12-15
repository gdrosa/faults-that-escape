#!/usr/bin/env python3
"""Expand the external zero-day release-evidence collection without relabeling thesis cohorts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT = HERE / 'inputs'
BASE = ROOT / 'residual-taxonomy-labeling/security_subclass'
OUT = ROOT / 'material/datasets/security_release_evidence_20261012'
CUTOFF = '2026-10-12'
TRACKER_PAGE = 'https://projectzero.google/0day.html'
TRACKER_SHEET = 'https://docs.google.com/spreadsheets/d/1lkNJ0uQwbeC1ZTRrxdtuPLCIl7mlUreoKfSIgajnSyY/view'
FEED = 'https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-{year}.json.gz'
BOUNDS = ('versionStartIncluding', 'versionStartExcluding', 'versionEndIncluding', 'versionEndExcluding')
PLACEHOLDERS = {'', '*', '-', 'na', 'n/a', 'unknown', 'unspecified'}
RCA = 'https://googleprojectzero.github.io/0days-in-the-wild/0day-RCAs/2021/CVE-2021-1048.html'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def request(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'thesis-security-release-evidence/1.0'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.read()


def clean(value):
    if pd.isna(value):
        return ''
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.strftime('%Y-%m-%d')
    text = str(value).strip()
    return '' if text in ('???', '?', 'N/A') else text


def candidates():
    frame = pd.read_excel(INPUT / 'projectzero_tracker.xlsx', sheet_name='All')
    frame = frame[frame.CVE.astype(str).str.fullmatch(r'CVE-\d{4}-\d{4,}')].copy()
    assert frame.CVE.is_unique
    frame = frame.map(clean)
    # The patch date is not an exploitation date. Unknown dates remain unknown.
    future = frame['Date Patched'].str.fullmatch(r'\d{4}-\d{2}-\d{2}') & (frame['Date Patched'] > CUTOFF)
    frame = frame[~future]
    original = pd.read_csv(BASE / 'nvd_lifecycle_overlay.csv', keep_default_na=False)
    assert original.cve_id.is_unique and len(original) == 68
    metadata = pd.read_csv(ROOT / 'material/datasets/zeroday/cpp/zeroday_cpp.csv', keep_default_na=False)
    records = {}
    for row in original.to_dict('records'):
        cve = row['cve_id']
        linked = metadata[metadata.cve_id == cve]
        records[cve] = dict(cve_id=cve, dessert=True, projectzero=False,
                            original_nvd_verified=bool(row['affected_version_evidence']),
                            original_function_rows=int(row['dessert_vulnerable_function_rows']),
                            original_projects=';'.join(sorted(linked.project.unique())),
                            vendor='', product='', mechanism='', patch_date='', discovered_date='',
                            advisory='', analysis_url='', root_cause_analysis='')
    columns = {'Vendor': 'vendor', 'Product': 'product', 'Type': 'mechanism',
               'Date Patched': 'patch_date', 'Date Discovered': 'discovered_date',
               'Advisory': 'advisory', 'Analysis URL': 'analysis_url', 'Root Cause Analysis': 'root_cause_analysis'}
    for row in frame.to_dict('records'):
        cve = row['CVE']
        item = records.setdefault(cve, dict(cve_id=cve, dessert=False, projectzero=True,
                                            original_nvd_verified=False, original_function_rows=0,
                                            original_projects=''))
        item.update(projectzero=True, **{target: row[source] for source, target in columns.items()})
    return pd.DataFrame([records[key] for key in sorted(records)])


def versioned(match):
    if any(str(match.get(key, '')).strip().casefold() not in PLACEHOLDERS for key in BOUNDS):
        return True
    parts = re.split(r'(?<!\\):', str(match.get('criteria', '')))
    return len(parts) > 5 and parts[5].strip().casefold() not in PLACEHOLDERS


def vulnerable_matches(configurations):
    result = []
    def visit(node, parent_negated=False):
        negated = parent_negated ^ bool(node.get('negate', False))
        if not negated:
            result.extend(match for match in node.get('cpeMatch', []) if match.get('vulnerable') is True)
        for child in node.get('nodes', []):
            visit(child, negated)
    for configuration in configurations or []:
        visit(configuration)
    return result


def prepare():
    protocol_path = HERE / 'protocol.json'
    assert not protocol_path.exists(), 'Protocol already frozen'
    frame = candidates()
    frame.to_csv(INPUT / 'candidates.csv', index=False)
    paths = [Path(__file__), INPUT / 'projectzero_tracker.xlsx', INPUT / 'candidates.csv',
             BASE / 'nvd_lifecycle_overlay.csv', BASE / 'nvd_affected_version_evidence.csv',
             BASE / 'nvd_lifecycle_snapshot.json', ROOT / 'material/datasets/zeroday/cpp/zeroday_cpp.csv']
    for lang in ('cpp', 'java', 'python'):
        paths.append(ROOT / f'material/datasets/zeroday/{lang}/zeroday_{lang}.parquet')
    write(protocol_path, dict(created_utc=datetime.now(timezone.utc).isoformat(), cutoff=CUTOFF,
                             candidates=len(frame), projectzero_cves=int(frame.projectzero.sum()),
                             original_dessert_cves=int(frame.dessert.sum()),
                             overlap=int((frame.dessert & frame.projectzero).sum()),
                             selection='All valid CVE rows in the All worksheet with no future known patch date, plus the fixed original 68 CVEs',
                             zero_day_provenance='DESSERT source assertion and/or membership of the primary Google Project Zero in-the-wild tracker; kept distinct per case',
                             admission='Zero-day provenance plus an existing frozen NVD versioned vulnerable CPE, a new non-negated versioned vulnerable NVD CPE, or a separately documented primary-source version statement',
                             primary_supplement='CVE-2021-1048: upstream stable-version ranges explicitly documented by Google Project Zero; no inference of specific Android firmware versions',
                             non_admission='A CVE, exploitation flag, vulnerable product without version evidence, or patch commit alone does not establish admission',
                             unit='Unique CVE; code-recovery observations are a separate layer and do not multiply the CVE count',
                             invariants='No released taxonomy, residuality or prediction labels are changed; no enrichment estimate is recomputed from this externally selected positive collection',
                             input_sha256={str(path.relative_to(ROOT)): digest(path) for path in paths},
                             original_nvd_confirmed=65, original_nvd_coverage_denominator=68,
                             scope='Evidence expansion, not representative prevalence estimation or a statistical equivalence test'))
    print('Frozen candidate universe:', len(frame), flush=True)


def fetch_year(year, wanted):
    cache = INPUT / 'nvd_feeds'
    records = INPUT / 'nvd_records'
    cache.mkdir(exist_ok=True)
    records.mkdir(exist_ok=True)
    receipt = cache / f'{year}.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    url = FEED.format(year=year)
    for attempt in range(3):
        compressed = request(url)
        uncompressed = gzip.decompress(compressed)
        meta_data = request(url.removesuffix('.json.gz') + '.meta')
        meta = dict(line.split(':', 1) for line in meta_data.decode().splitlines() if ':' in line)
        actual = hashlib.sha256(uncompressed).hexdigest()
        if actual == meta.get('sha256', '').strip().lower():
            break
        if attempt == 2:
            raise RuntimeError(f'NVD {year} feed/metadata hash mismatch')
        time.sleep(2)
    feed = json.loads(uncompressed)
    found = []
    for wrapper in feed.get('vulnerabilities', []):
        record = wrapper['cve']
        if record['id'] in wanted:
            write(records / (record['id'] + '.json'), record)
            found.append(record['id'])
    (cache / f'{year}.json.gz').write_bytes(compressed)
    (cache / f'{year}.meta').write_bytes(meta_data)
    result = dict(year=year, url=url, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                  last_modified=meta.get('lastModifiedDate', '').strip(),
                  compressed_sha256=hashlib.sha256(compressed).hexdigest(),
                  uncompressed_sha256=actual, expected_uncompressed_sha256=meta['sha256'].strip(),
                  compressed_bytes=len(compressed), found=sorted(found), missing=sorted(wanted - set(found)))
    write(receipt, result)
    print('NVD year completed:', year, 'found', len(found), 'missing', len(result['missing']), flush=True)
    return result


def fetch():
    assert (HERE / 'protocol.json').exists()
    frame = pd.read_csv(INPUT / 'candidates.csv', keep_default_na=False)
    selected = frame[frame.projectzero]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(fetch_year, year, set(group.cve_id))
                for year, group in selected.groupby(selected.cve_id.str.split('-').str[1])]
        receipts = [future.result() for future in as_completed(jobs)]
    write(INPUT / 'nvd_feed_manifest.json', sorted(receipts, key=lambda x: x['year']))
    primary = INPUT / 'primary'
    primary.mkdir(exist_ok=True)
    data = request(RCA)
    (primary / 'CVE-2021-1048.html').write_bytes(data)
    write(primary / 'manifest.json', dict(url=RCA, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                                          sha256=hashlib.sha256(data).hexdigest()))


def build():
    protocol = json.loads((HERE / 'protocol.json').read_text())
    for name, expected in protocol['input_sha256'].items():
        assert digest(ROOT / name) == expected, name
    OUT.mkdir(exist_ok=True)
    frame = pd.read_csv(INPUT / 'candidates.csv', keep_default_na=False)
    original_matches = pd.read_csv(BASE / 'nvd_affected_version_evidence.csv', keep_default_na=False)
    primary_text = (INPUT / 'primary/CVE-2021-1048.html').read_text()
    assert 'CVE-2021-1048' in primary_text and '5.8.4' in primary_text and '5.8.7' in primary_text
    stable = [('5.8.4', '5.8.7'), ('5.4.61', '5.4.63'), ('4.19.142', '4.19.143'),
              ('4.14.195', '4.14.196'), ('4.9.234', '4.9.235'), ('4.4.234', '4.4.235')]
    matches, cases = [], []
    for item in frame.to_dict('records'):
        cve = item['cve_id']
        evidence = []
        old = original_matches[(original_matches.cve_id == cve) & original_matches.affected_version_evidence]
        for row in old.to_dict('records'):
            row.update(source='frozen_original_nvd', source_url='https://nvd.nist.gov/vuln/detail/' + cve,
                       evidence_scope='versioned vulnerable CPE', product='', version='', version_type='')
            evidence.append(row)
        record_path = INPUT / 'nvd_records' / (cve + '.json')
        status = 'original_frozen_snapshot' if item['dessert'] else 'record_missing'
        record_sha = ''
        if record_path.exists():
            record = json.loads(record_path.read_text())
            assert record['id'] == cve
            status = record.get('vulnStatus', '')
            record_sha = digest(record_path)
            if status != 'Rejected':
                for match in vulnerable_matches(record.get('configurations', [])):
                    if versioned(match):
                        evidence.append(dict(cve_id=cve, criteria=match.get('criteria', ''),
                                             match_criteria_id=match.get('matchCriteriaId', ''),
                                             version_start_including=match.get('versionStartIncluding', ''),
                                             version_start_excluding=match.get('versionStartExcluding', ''),
                                             version_end_including=match.get('versionEndIncluding', ''),
                                             version_end_excluding=match.get('versionEndExcluding', ''),
                                             affected_version_evidence=True, source='new_nvd_snapshot',
                                             source_url='https://nvd.nist.gov/vuln/detail/' + cve,
                                             evidence_scope='versioned vulnerable CPE', product='', version='', version_type=''))
        if cve == 'CVE-2021-1048':
            for lower, upper in stable:
                assert lower in primary_text and upper in primary_text
                evidence.append(dict(cve_id=cve, criteria='', match_criteria_id='',
                                     version_start_including=lower, version_start_excluding='',
                                     version_end_including=upper, version_end_excluding='',
                                     affected_version_evidence=True, source='google_projectzero_rca',
                                     source_url=RCA, evidence_scope='Affected upstream stable Linux releases; specific Android firmware not inferred',
                                     product='Linux kernel', version='', version_type='stable'))
        confirmed = bool(evidence) and status != 'Rejected'
        if status == 'Rejected':
            evidence = []
        item.update(release_evidence_confirmed=confirmed, nvd_status=status, nvd_record_sha256=record_sha,
                    release_evidence_sources=';'.join(sorted({row['source'] for row in evidence})),
                    zero_day_provenance=';'.join(source for source, available in
                                               [('dessert_source_assertion', item['dessert']), ('google_projectzero_tracker', item['projectzero'])] if available),
                    zero_day_tracker_url=TRACKER_SHEET if item['projectzero'] else '',
                    released_taxonomy_label_changed=False)
        cases.append(item)
        matches.extend(evidence)
    catalogue = pd.DataFrame(cases)
    assert catalogue.cve_id.is_unique and len(catalogue) == protocol['candidates']
    catalogue.to_csv(OUT / 'zero_day_release_catalogue.csv', index=False)
    pd.DataFrame(matches).drop_duplicates().to_csv(OUT / 'affected_version_evidence.csv', index=False)
    confirmed = catalogue[catalogue.release_evidence_confirmed]
    original = catalogue[catalogue.dessert]
    additional = catalogue[~catalogue.dessert]
    new_confirmed = additional[additional.release_evidence_confirmed]
    linked_functions = []
    code_coverage = []
    for lang in ('cpp', 'java', 'python'):
        source = ROOT / f'material/datasets/zeroday/{lang}/zeroday_{lang}.parquet'
        data = pd.read_parquet(source)
        linked = data[data.cve_id.isin(confirmed.cve_id)].copy()
        linked['release_evidence_layer'] = 'CVE-level affected version evidence; exact function presence in that version not independently revalidated'
        linked['function_source'] = 'frozen_existing_' + lang
        linked_functions.append(linked)
        code_coverage.append(dict(language=lang, cves=int(linked.cve_id.nunique()), functions=len(linked)))
    functions = pd.concat(linked_functions, ignore_index=True)
    functions.to_parquet(OUT / 'source_linked_functions.parquet', index=False)
    functions.drop(columns=['code']).to_csv(OUT / 'source_linked_functions.csv', index=False)
    summary = dict(schema='zero-day-release-evidence-expansion-v1', generated_utc=datetime.now(timezone.utc).isoformat(),
                   cutoff=CUTOFF, candidate_cves=len(catalogue), confirmed_release_cves=len(confirmed),
                   original_cves=len(original), original_nvd_confirmed=65,
                   original_now_release_confirmed=int(original.release_evidence_confirmed.sum()),
                   new_candidate_cves=len(additional), new_confirmed_cves=len(new_confirmed),
                   unresolved_cves=int((~catalogue.release_evidence_confirmed).sum()),
                   original_unresolved_cves=original.loc[~original.release_evidence_confirmed, 'cve_id'].tolist(),
                   confirmed_projectzero_cves=int(confirmed.projectzero.sum()),
                   projectzero_dessert_overlap=int((catalogue.projectzero & catalogue.dessert).sum()),
                   confirmed_vendors=int(confirmed.loc[confirmed.projectzero, 'vendor'].nunique()),
                   confirmed_vendor_counts=confirmed.loc[confirmed.projectzero, 'vendor'].value_counts().to_dict(),
                   confirmed_product_counts=confirmed.loc[confirmed.projectzero, 'product'].value_counts().to_dict(),
                   source_linked_code_coverage=code_coverage,
                   mechanism_odc_overlay_unchanged=True, taxonomy_and_prediction_labels_unchanged=True,
                   enrichment_estimates_unchanged=True,
                   interpretation='Positive documentary evidence that source-asserted historical zero-days affect delivered software versions; no representative sampling, new enrichment estimate, or equivalence claim',
                   input_protocol_sha256=digest(HERE / 'protocol.json'),
                   output_sha256={p.name:digest(p) for p in OUT.glob('*') if p.is_file() and p.name != 'summary.json'})
    write(OUT / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'fetch', 'build'))
    args = parser.parse_args()
    {'prepare': prepare, 'fetch': fetch, 'build': build}[args.phase]()


if __name__ == '__main__':
    main()
