#!/usr/bin/env python3
"""Check every initially unresolved case against the publisher's official CNA record."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil

import pandas as pd

from expand_release_evidence import HERE, INPUT, OUT, digest, request, write


def concrete(value):
    value = str(value or '').strip()
    return value not in ('0', '0.0.0') and bool(re.fullmatch(r'v?\d+(?:[.\-_+~][0-9A-Za-z]+)*', value))


def version_statements(record):
    if record.get('cveMetadata', {}).get('state') != 'PUBLISHED':
        return []
    result = []
    cna = record.get('containers', {}).get('cna', {})
    for product in cna.get('affected', []):
        for version in product.get('versions', []):
            if version.get('status') != 'affected':
                continue
            if not any(concrete(version.get(key)) for key in ('version', 'lessThan', 'lessThanOrEqual')):
                continue
            result.append(dict(vendor=product.get('vendor', ''), product=product.get('product', ''),
                               version=version.get('version', ''), version_end_excluding=version.get('lessThan', ''),
                               version_end_including=version.get('lessThanOrEqual', ''),
                               version_type=version.get('versionType', ''), changes_json=json.dumps(version.get('changes', [])),
                               provider=cna.get('providerMetadata', {}).get('shortName', ''),
                               supporting_information=json.dumps(product.get('supportingInformation', []))))
    return result


def main():
    assert not (HERE / 'primary_refinement_protocol.json').exists(), 'Already refined'
    for source, target in [('zero_day_release_catalogue.csv', 'catalogue_v1_nvd.csv'),
                           ('affected_version_evidence.csv', 'affected_version_evidence_v1_nvd.csv'),
                           ('summary.json', 'summary_v1_nvd.json')]:
        shutil.copy2(OUT / source, OUT / target)
    catalogue = pd.read_csv(OUT / 'catalogue_v1_nvd.csv', keep_default_na=False)
    unresolved = catalogue.loc[~catalogue.release_evidence_confirmed, 'cve_id'].tolist()
    write(HERE / 'primary_refinement_protocol.json', dict(
        created_utc=datetime.now(timezone.utc).isoformat(), phase='Systematic follow-up of every v1 unresolved case',
        cves=unresolved, cve_count=len(unresolved),
        rule='Published official CNA record with status affected and a concrete numeric version or explicit numeric upper bound; no wildcard, unspecified, product-only or hardware-model inference',
        source='Official CVE List V5 publisher CNA container; ADP containers are not used for admission',
        interpretation='Additional affected-version documentary evidence, with a source different from the NVD configurations',
        input_sha256={'script': digest(Path(__file__)), 'catalogue': digest(OUT / 'catalogue_v1_nvd.csv'),
                      'evidence': digest(OUT / 'affected_version_evidence_v1_nvd.csv')}))
    cache = INPUT / 'cna_records'
    cache.mkdir(exist_ok=True)
    def fetch(cve):
        year, number = cve.split('-')[1:]
        url = f'https://raw.githubusercontent.com/CVEProject/cvelistV5/main/cves/{year}/{number[:-3]}xxx/{cve}.json'
        data = request(url)
        path = cache / (cve + '.json')
        path.write_bytes(data)
        record = json.loads(data)
        assert record['cveMetadata']['cveId'] == cve
        return dict(cve_id=cve, url=url, sha256=digest(path), retrieved_utc=datetime.now(timezone.utc).isoformat()), version_statements(record)
    with ThreadPoolExecutor(max_workers=4) as pool:
        retrieved = list(pool.map(fetch, unresolved))
    evidence = pd.read_csv(OUT / 'affected_version_evidence_v1_nvd.csv', keep_default_na=False)
    additions, source_rows = [], []
    for (manifest, statements) in retrieved:
        source_rows.append(manifest)
        cve = manifest['cve_id']
        if not statements:
            continue
        for statement in statements:
            statement.update(cve_id=cve, criteria='', match_criteria_id='', version_start_including='', version_start_excluding='',
                             affected_version_evidence=True, source='official_cna_affected_versions',
                             source_url=manifest['url'], evidence_scope='Publisher states affected software version or numeric version boundary')
            additions.append(statement)
        mask = catalogue.cve_id.eq(cve)
        assert mask.sum() == 1 and not catalogue.loc[mask, 'release_evidence_confirmed'].iloc[0]
        catalogue.loc[mask, 'release_evidence_confirmed'] = True
        catalogue.loc[mask, 'release_evidence_sources'] = 'official_cna_affected_versions'
    write(INPUT / 'cna_manifest.json', source_rows)
    catalogue.to_csv(OUT / 'zero_day_release_catalogue.csv', index=False)
    combined = pd.concat([evidence, pd.DataFrame(additions)], ignore_index=True).fillna('')
    combined.to_csv(OUT / 'affected_version_evidence.csv', index=False)
    summary = json.loads((OUT / 'summary_v1_nvd.json').read_text())
    confirmed = catalogue[catalogue.release_evidence_confirmed]
    summary.update(confirmed_release_cves=len(confirmed),
                   original_now_release_confirmed=int(confirmed.dessert.sum()),
                   new_confirmed_cves=int((~confirmed.dessert).sum()),
                   unresolved_cves=int((~catalogue.release_evidence_confirmed).sum()),
                   confirmed_projectzero_cves=int(confirmed.projectzero.sum()),
                   primary_refinement_added_cves=len({x['cve_id'] for x in additions}),
                   primary_refinement_added_ids=sorted({x['cve_id'] for x in additions}),
                   primary_refinement_protocol_sha256=digest(HERE / 'primary_refinement_protocol.json'),
                   confirmed_vendor_counts=confirmed.loc[confirmed.projectzero, 'vendor'].value_counts().to_dict(),
                   confirmed_product_counts=confirmed.loc[confirmed.projectzero, 'product'].value_counts().to_dict(),
                   confirmed_vendors=int(confirmed.loc[confirmed.projectzero, 'vendor'].nunique()),
                   output_sha256={p.name:digest(p) for p in OUT.glob('*') if p.is_file() and p.name != 'summary.json'})
    write(OUT / 'summary.json', summary)
    print('Primary-source follow-up:',summary['primary_refinement_added_ids'],flush=True)
    print('Confirmed:',len(confirmed),'unresolved:',summary['unresolved_cves'],flush=True)


if __name__ == '__main__':
    main()
