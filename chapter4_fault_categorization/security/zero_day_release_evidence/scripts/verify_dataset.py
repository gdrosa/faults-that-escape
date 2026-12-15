#!/usr/bin/env python3
"""Independently check source identities, admission evidence and recovered code."""
import gzip
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT = HERE / 'inputs'
OUT = ROOT / 'material/datasets/security_release_evidence_20261012'
BASE = ROOT / 'residual-taxonomy-labeling/security_subclass'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nvd_statements(record):
    result = []
    stack = [(configuration, False) for configuration in record.get('configurations', [])]
    while stack:
        node, inherited = stack.pop()
        negated = inherited != bool(node.get('negate', False))
        if not negated:
            result.extend(match for match in node.get('cpeMatch', []) if match.get('vulnerable') is True)
        stack.extend((child, negated) for child in node.get('nodes', []))
    return result


def signature(row):
    return tuple(str(row.get(key, '')) for key in ('criteria', 'version_start_including', 'version_start_excluding',
                                                 'version_end_including', 'version_end_excluding'))


def main():
    protocol = json.loads((HERE / 'protocol.json').read_text())
    for relative, expected in protocol['input_sha256'].items():
        assert sha(ROOT / relative) == expected, relative
    refinement = json.loads((HERE / 'primary_refinement_protocol.json').read_text())
    assert sha(HERE / 'refine_primary_versions.py') == refinement['input_sha256']['script']
    assert sha(OUT / 'catalogue_v1_nvd.csv') == refinement['input_sha256']['catalogue']
    assert sha(OUT / 'affected_version_evidence_v1_nvd.csv') == refinement['input_sha256']['evidence']
    recovery = json.loads((HERE / 'source_recovery_protocol.json').read_text())
    assert sha(HERE / 'recover_patch_sources.py') == recovery['input_sha256']['script']
    assert sha(OUT / 'zero_day_release_catalogue.csv') == recovery['input_sha256']['catalogue']
    assert sha(HERE / 'protocol.json') == json.loads((OUT / 'summary.json').read_text())['input_protocol_sha256']
    summary = json.loads((OUT / 'summary.json').read_text())
    for name, expected in summary['output_sha256'].items():
        assert sha(OUT / name) == expected, name
    catalogue = pd.read_csv(OUT / 'zero_day_release_catalogue.csv', keep_default_na=False)
    evidence = pd.read_csv(OUT / 'affected_version_evidence.csv', keep_default_na=False)
    original = pd.read_csv(BASE / 'nvd_lifecycle_overlay.csv', keep_default_na=False)
    tracker = pd.read_excel(INPUT / 'projectzero_tracker.xlsx', sheet_name='All')
    tracker = tracker[tracker.CVE.astype(str).str.fullmatch(r'CVE-\d{4}-\d{4,}')]
    assert tracker.CVE.is_unique and catalogue.cve_id.is_unique
    expected = set(tracker.CVE) | set(original.cve_id)
    assert expected == set(catalogue.cve_id)
    assert len(expected) == 472
    assert set(catalogue.loc[catalogue.dessert, 'cve_id']) == set(original.cve_id)
    assert set(catalogue.loc[catalogue.projectzero, 'cve_id']) == set(tracker.CVE)
    assert not catalogue.released_taxonomy_label_changed.any()
    confirmed_ids = set(catalogue.loc[catalogue.release_evidence_confirmed, 'cve_id'])
    assert confirmed_ids == set(evidence.cve_id)
    assert catalogue.loc[catalogue.release_evidence_confirmed, 'zero_day_provenance'].str.len().gt(0).all()
    raw = {}
    feed_checks = 0
    for receipt in json.loads((INPUT / 'nvd_feed_manifest.json').read_text()):
        compressed = (INPUT / 'nvd_feeds' / (receipt['year'] + '.json.gz')).read_bytes()
        assert hashlib.sha256(compressed).hexdigest() == receipt['compressed_sha256']
        uncompressed = gzip.decompress(compressed)
        assert hashlib.sha256(uncompressed).hexdigest() == receipt['uncompressed_sha256'].lower() == receipt['expected_uncompressed_sha256'].lower()
        meta = dict(line.split(':', 1) for line in (INPUT / 'nvd_feeds' / (receipt['year'] + '.meta')).read_text().splitlines() if ':' in line)
        assert meta['sha256'].strip().lower() == receipt['uncompressed_sha256']
        wanted = set(receipt['found'])
        assert not receipt['missing']
        data = json.loads(uncompressed)
        for wrapper in data['vulnerabilities']:
            record = wrapper['cve']
            if record['id'] in wanted:
                path = INPUT / 'nvd_records' / (record['id'] + '.json')
                assert json.loads(path.read_text()) == record
                raw[record['id']] = record
        feed_checks += 1
        print('Verified feed:', receipt['year'], flush=True)
    assert len(raw) == len(tracker)
    frozen = pd.read_csv(BASE / 'nvd_affected_version_evidence.csv', keep_default_na=False)
    evidence_checks = 0
    for cve, rows in evidence.groupby('cve_id'):
        for row in rows.to_dict('records'):
            kind = row['source']
            if kind == 'frozen_original_nvd':
                options = frozen[(frozen.cve_id == cve) & frozen.affected_version_evidence]
                assert signature(row) in {signature(x) for x in options.to_dict('records')}
            elif kind == 'new_nvd_snapshot':
                record = raw[cve]
                assert record.get('vulnStatus') != 'Rejected'
                options = nvd_statements(record)
                mapped = [dict(criteria=x.get('criteria', ''), version_start_including=x.get('versionStartIncluding', ''),
                               version_start_excluding=x.get('versionStartExcluding', ''), version_end_including=x.get('versionEndIncluding', ''),
                               version_end_excluding=x.get('versionEndExcluding', '')) for x in options]
                assert signature(row) in {signature(x) for x in mapped}
                parts = re.split(r'(?<!\\):', row['criteria'])
                value = parts[5] if len(parts) > 5 else ''
                placeholders = {'', '*', '-', 'na', 'n/a', 'unknown', 'unspecified'}
                assert value.lower() not in placeholders or any(str(row[key]).lower() not in placeholders for key in
                                                              ('version_start_including', 'version_start_excluding', 'version_end_including', 'version_end_excluding'))
                assert catalogue.set_index('cve_id').loc[cve, 'nvd_record_sha256'] == sha(INPUT / 'nvd_records' / (cve + '.json'))
            elif kind == 'google_projectzero_rca':
                assert cve == 'CVE-2021-1048'
                html = (INPUT / 'primary/CVE-2021-1048.html').read_text()
                assert row['version_start_including'] in html and row['version_end_including'] in html
                assert row['product'] == 'Linux kernel'
            elif kind == 'official_cna_affected_versions':
                record = json.loads((INPUT / 'cna_records' / (cve + '.json')).read_text())
                assert record['cveMetadata']['cveId'] == cve and record['cveMetadata']['state'] == 'PUBLISHED'
                cna = record['containers']['cna']
                assert cna['providerMetadata']['shortName'] == row['provider']
                options = [(product, version) for product in cna.get('affected', [])
                           for version in product.get('versions', []) if version.get('status') == 'affected']
                assert any(product.get('product', '') == row['product'] and version.get('version', '') == row['version']
                           and version.get('lessThan', '') == row['version_end_excluding']
                           and version.get('lessThanOrEqual', '') == row['version_end_including'] for product, version in options)
                assert re.fullmatch(r'v?\d+(?:[.\-_+~][0-9A-Za-z]+)*', row['version']) or any(
                    re.fullmatch(r'v?\d+(?:[.\-_+~][0-9A-Za-z]+)*', row[key]) for key in ('version_end_including', 'version_end_excluding'))
            else:
                raise AssertionError(kind)
            evidence_checks += 1
    sources = {kind:set(group.cve_id) for kind, group in evidence.groupby('source')}
    nvd_ids = sources['frozen_original_nvd'] | sources['new_nvd_snapshot']
    assert len(nvd_ids) == 451 and len(sources['official_cna_affected_versions']) == 2 and len(sources['google_projectzero_rca']) == 1
    assert not nvd_ids & (sources['official_cna_affected_versions'] | sources['google_projectzero_rca'])
    assert len(confirmed_ids) == summary['confirmed_release_cves'] == 454
    assert len(set(original.cve_id) & confirmed_ids) == summary['original_now_release_confirmed'] == 66
    assert len(confirmed_ids - set(original.cve_id)) == summary['new_confirmed_cves'] == 388
    patch = pd.read_parquet(OUT / 'new_patch_functions.parquet')
    assert not patch.duplicated(['cve_id', 'project', 'fixing_commit', 'filename', 'start_line', 'end_line']).any()
    assert set(patch.cve_id) <= confirmed_ids - set(original.cve_id)
    for row in patch.to_dict('records'):
        path = HERE / row['source_file_before_local']
        assert sha(path) == row['source_file_before_sha256']
        lines = path.read_text().splitlines(keepends=True)
        assert ''.join(lines[row['start_line'] - 1:row['end_line']]) == row['code']
        assert hashlib.sha256(row['code'].encode()).hexdigest() == row['code_sha256']
        metadata_text = (path.parent / 'commit.json').read_text()
        metadata = json.loads(metadata_text.split('\n', 1)[1] if metadata_text.startswith(")]}'") else metadata_text)
        parent = metadata['parents'][0]
        parent = parent['sha'] if isinstance(parent, dict) else parent
        assert parent == row['before_commit']
    source = pd.read_parquet(OUT / 'source_linked_functions.parquet')
    code_cases = set(source.cve_id) | set(patch.cve_id)
    assert len(patch) == 19 and patch.cve_id.nunique() == 5 and len(code_cases) == 71
    coverage = []
    for cve in sorted(code_cases):
        coverage.append(dict(cve_id=cve, frozen_source_observations=int(source.cve_id.eq(cve).sum()),
                             recovered_patch_methods=int(patch.cve_id.eq(cve).sum())))
    pd.DataFrame(coverage).to_csv(OUT / 'code_backed_case_coverage.csv', index=False)
    report = dict(status='PASS', protected_input_hashes_checked=len(protocol['input_sha256']),
                  unique_candidates=len(catalogue), primary_tracker_cases=len(tracker), overlap=7,
                  nvd_feed_hashes_verified=feed_checks, nvd_records_verified=len(raw),
                  version_evidence_statements_checked=evidence_checks, nvd_confirmed_cves=len(nvd_ids),
                  cna_confirmed_cves=2, primary_rca_confirmed_cves=1, confirmed_cves=454,
                  unresolved_cves=18, recovered_methods_checked=len(patch), recovered_case_count=5,
                  source_linked_confirmed_case_count=len(code_cases),
                  original_datasets_and_overlays_unchanged=True, no_taxonomy_or_prediction_relabeling=True)
    (HERE / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    summary['confirmed_source_code_cves'] = len(code_cases)
    summary['output_sha256']['code_backed_case_coverage.csv'] = sha(OUT / 'code_backed_case_coverage.csv')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
