#!/usr/bin/env python3
"""Build an immutable, row-preserving ledger of every local source corpus.

This is deliberately a *source* ledger rather than the final analytical
dataset.  It preserves ambiguous candidate labels and duplicate source rows,
and it keeps the released Python predictor cohort as a view that can later be
linked to the full Python populations.  Metric extraction may therefore start
without pretending that absent C/C++ or Java census rows were recovered.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import math
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]

SOURCES = {
    "cpp_dsn_residual": ROOT / "material/datasets/cpp/residual_post_release.csv",
    "cpp_local_nonresidual_candidates": ROOT / "material/datasets/pools/cppbugs_nores.csv",
    "cpp_released_nonresidual_sample": ROOT / "material/datasets/cpp/nonresidual_pre_release_sample.csv",
    "java_dsn_residual": ROOT / "material/datasets/java/residual_post_release.csv",
    "java_local_nonresidual_candidates": ROOT / "material/datasets/pools/JAVABUGS_ALL_NORES.csv",
    "java_released_nonresidual_sample": ROOT / "material/datasets/java/nonresidual_pre_release_sample.csv",
    "python_pyresbugs_public": ROOT / "material/source_archives/PyResBugs.xlsx",
    "python_pyresbugs_metric_provenance": ROOT / "material/source_archives/PyResBugs_metric_complete.xlsx",
    "python_historical_comparison": Path(
        "/mnt/ssd/giuseppe/fault_pred/new_training/dataset/metrics_output_with_entropy.csv"
    ),
    "python_released_predictor": ROOT / "material/source_archives/DSN2026_Python_rep_package.zip",
}
PYTHON_PREDICTOR_MEMBER = "rep_package/dataset/Python_res_nores_dataset.jsonl"
PYTHON_BUGSINPY_MEMBER = "rep_package/dataset/BugsInPy_classified.jsonl"

LEDGER_COLUMNS = [
    "row_id",
    "source_corpus",
    "source_artifact_sha256",
    "source_row_number",
    "language",
    "population_role",
    "cohort_role",
    "residuality",
    "label_status",
    "label_evidence",
    "included_in_extractable_universe",
    "repo_url",
    "repo_slug",
    "project",
    "fixing_commit_sha",
    "faulty_revision",
    "faulty_revision_kind",
    "identity_enrichment_status",
    "path",
    "path_candidates_json",
    "function_name",
    "class_name",
    "faulty_code",
    "fixed_code",
    "faulty_code_sha256",
    "fixed_code_sha256",
    "issue_url",
    "native_index",
    "released_split",
    "released_dataset_origin",
    "source_classification",
    "source_label",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null", "<na>"} else text


def decode_literal_source(value: Any) -> str:
    """Decode the literal escapes used by the public PyResBugs workbook."""
    text = clean(value)
    if not text:
        return ""
    return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")


def normalize_repo(value: Any) -> tuple[str, str]:
    text = clean(value)
    if not text:
        return "", ""
    text = re.sub(r"^git\+", "", text)
    text = text.replace("git@github.com:", "https://github.com/")
    match = re.search(r"github\.com/([^/]+)/([^/#?]+)", text, flags=re.I)
    if not match:
        return text.rstrip("/"), ""
    owner, repo = match.group(1), re.sub(r"\.git$", "", match.group(2))
    canonical = f"https://github.com/{owner}/{repo}"
    return canonical, f"{owner.lower()}/{repo.lower()}"


def normalize_sha(value: Any) -> str:
    text = clean(value)
    match = re.search(r"(?i)\b[0-9a-f]{7,40}\b", text)
    return match.group(0).lower() if match else ""


def code_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest() if value else ""


SOURCE_PATH_FOR_CORPUS = {
    "cpp_dsn_residual": SOURCES["cpp_dsn_residual"],
    "cpp_local_nonresidual_candidates": SOURCES["cpp_local_nonresidual_candidates"],
    "cpp_released_nonresidual_sample_only": SOURCES["cpp_released_nonresidual_sample"],
    "java_dsn_residual": SOURCES["java_dsn_residual"],
    "java_local_nonresidual_candidates": SOURCES["java_local_nonresidual_candidates"],
    "java_released_nonresidual_sample_only": SOURCES["java_released_nonresidual_sample"],
    "python_pyresbugs_public": SOURCES["python_pyresbugs_public"],
    "python_historical_comparison": SOURCES["python_historical_comparison"],
    "python_released_predictor": SOURCES["python_released_predictor"],
    "python_bugsinpy_external": SOURCES["python_released_predictor"],
}


@functools.lru_cache(maxsize=None)
def source_artifact_sha256(corpus: str) -> str:
    return sha256_file(SOURCE_PATH_FOR_CORPUS[corpus])


def stable_row_id(corpus: str, ordinal: int, row: dict[str, Any]) -> str:
    # Source bytes + preserved ordinal are the primary identity. Natural keys
    # remain secondary diagnostics because duplicate paper observations must
    # not collapse.
    identity = "\x1f".join([corpus, source_artifact_sha256(corpus), str(ordinal)])
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def base_record(corpus: str, ordinal: int, **values: Any) -> dict[str, Any]:
    record: dict[str, Any] = {column: "" for column in LEDGER_COLUMNS}
    record.update(values)
    record["source_corpus"] = corpus
    record["source_artifact_sha256"] = source_artifact_sha256(corpus)
    record["source_row_number"] = int(ordinal)
    record["included_in_extractable_universe"] = bool(
        values.get("included_in_extractable_universe", True)
    )
    record["faulty_code"] = clean(record.get("faulty_code"))
    record["fixed_code"] = clean(record.get("fixed_code"))
    record["faulty_code_sha256"] = code_hash(record["faulty_code"])
    record["fixed_code_sha256"] = code_hash(record["fixed_code"])
    record["row_id"] = stable_row_id(corpus, ordinal, record)
    return record


def chunk_records(path: Path, usecols: list[str]) -> Iterator[tuple[int, dict[str, Any]]]:
    ordinal = 0
    for frame in pd.read_csv(path, usecols=usecols, chunksize=10_000, low_memory=False):
        for values in frame.to_dict(orient="records"):
            ordinal += 1
            yield ordinal, values


def cpp_residual() -> Iterator[dict[str, Any]]:
    fields = [
        "buggy_sha", "commit", "faulty_code", "fixed_code", "function_name", "path",
        "project", "repo_url", "linked_issue_url",
    ]
    for ordinal, row in chunk_records(SOURCES["cpp_dsn_residual"], fields):
        repo_url, repo_slug = normalize_repo(row.get("repo_url"))
        yield base_record(
            "cpp_dsn_residual", ordinal, language="cpp", population_role="paper_census",
            cohort_role="c_cpp_java_paper_population", residuality="residual",
            label_status="verified_dataset_membership", label_evidence="DSN post-release corpus",
            repo_url=repo_url, repo_slug=repo_slug, project=clean(row.get("project")),
            fixing_commit_sha=normalize_sha(row.get("commit")),
            faulty_revision=normalize_sha(row.get("buggy_sha")),
            faulty_revision_kind="explicit_faulty_sha", path=clean(row.get("path")),
            function_name=clean(row.get("function_name")), faulty_code=row.get("faulty_code"),
            fixed_code=row.get("fixed_code"), issue_url=clean(row.get("linked_issue_url")),
        )


def cpp_candidates() -> Iterator[dict[str, Any]]:
    fields = [
        "class_name", "commit", "fault_free_code", "faulty_code", "function_name",
        "label_residuo", "original_index", "path", "repo_url",
    ]
    for ordinal, row in chunk_records(SOURCES["cpp_local_nonresidual_candidates"], fields):
        source_label = clean(row.get("label_residuo")).lower()
        if source_label == "non_residuo":
            residuality, status = "non_residual", "explicit_source_label"
        elif source_label == "residuo":
            residuality, status = "residual", "contradicts_candidate_pool_name"
        else:
            residuality, status = "unknown", "candidate_requires_lifecycle_audit"
        fixing = normalize_sha(row.get("commit"))
        repo_url, repo_slug = normalize_repo(row.get("repo_url"))
        yield base_record(
            "cpp_local_nonresidual_candidates", ordinal, language="cpp",
            population_role="local_recovery_candidate", cohort_role="expanded_population_candidate",
            residuality=residuality, label_status=status,
            label_evidence="label_residuo plus source filename; unresolved blanks are not coerced",
            repo_url=repo_url, repo_slug=repo_slug, project=repo_slug.split("/")[-1] if repo_slug else "",
            fixing_commit_sha=fixing, faulty_revision=f"{fixing}^" if fixing else "",
            faulty_revision_kind="first_parent_ref_unresolved", path=clean(row.get("path")),
            function_name=clean(row.get("function_name")), class_name=clean(row.get("class_name")),
            faulty_code=row.get("faulty_code"), fixed_code=row.get("fault_free_code"),
            native_index=clean(row.get("original_index")), source_label=source_label,
        )


def natural_identity(repo: Any, commit: Any, path: Any, function: Any) -> tuple[str, str, str, str]:
    _, slug = normalize_repo(repo)
    return (slug, normalize_sha(commit), clean(path).lstrip("/"), clean(function))


def cpp_sample_supplement() -> Iterator[dict[str, Any]]:
    pool_fields = ["repo_url", "commit", "path", "function_name"]
    pool_keys = {
        natural_identity(row.get("repo_url"), row.get("commit"), row.get("path"), row.get("function_name"))
        for _, row in chunk_records(SOURCES["cpp_local_nonresidual_candidates"], pool_fields)
    }
    fields = [
        "buggy_sha", "class_name", "commit", "faulty_code", "fixed_code", "function_name",
        "linked_issue_url", "path", "project", "repo_url", "classification",
    ]
    kept = 0
    for ordinal, row in chunk_records(SOURCES["cpp_released_nonresidual_sample"], fields):
        key = natural_identity(row.get("repo_url"), row.get("commit"), row.get("path"), row.get("function_name"))
        if key in pool_keys:
            continue
        kept += 1
        repo_url, repo_slug = normalize_repo(row.get("repo_url"))
        yield base_record(
            "cpp_released_nonresidual_sample_only", ordinal, language="cpp",
            population_role="released_sample_supplement", cohort_role="c_cpp_java_paper_population",
            residuality="non_residual", label_status="verified_released_pre_release_sample",
            label_evidence="classification=pre-release and natural identity absent from local pool",
            repo_url=repo_url, repo_slug=repo_slug, project=clean(row.get("project")),
            fixing_commit_sha=normalize_sha(row.get("commit")),
            faulty_revision=normalize_sha(row.get("buggy_sha")),
            faulty_revision_kind="explicit_faulty_sha", path=clean(row.get("path")),
            function_name=clean(row.get("function_name")), class_name=clean(row.get("class_name")),
            faulty_code=row.get("faulty_code"), fixed_code=row.get("fixed_code"),
            issue_url=clean(row.get("linked_issue_url")),
            source_classification=clean(row.get("classification")).lower(),
        )
    if kept != 10:
        raise AssertionError(f"expected 10 C/C++ released-sample-only rows, found {kept}")


def java_residual() -> Iterator[dict[str, Any]]:
    fields = [
        "native_index", "repo_url", "commit", "path", "function_name", "faulty_code",
        "fault_free_code", "linked_issue_url",
    ]
    for ordinal, row in chunk_records(SOURCES["java_dsn_residual"], fields):
        fixing = normalize_sha(row.get("commit"))
        repo_url, repo_slug = normalize_repo(row.get("repo_url"))
        yield base_record(
            "java_dsn_residual", ordinal, language="java", population_role="paper_census",
            cohort_role="c_cpp_java_paper_population", residuality="residual",
            label_status="verified_dataset_membership", label_evidence="DSN post-release corpus",
            repo_url=repo_url, repo_slug=repo_slug, project=repo_slug.split("/")[-1] if repo_slug else "",
            fixing_commit_sha=fixing, faulty_revision=f"{fixing}^" if fixing else "",
            faulty_revision_kind="first_parent_ref_unresolved", path=clean(row.get("path")),
            function_name=clean(row.get("function_name")), faulty_code=row.get("faulty_code"),
            fixed_code=row.get("fault_free_code"), issue_url=clean(row.get("linked_issue_url")),
            native_index=clean(row.get("native_index")),
        )


def java_candidates() -> Iterator[dict[str, Any]]:
    fields = [
        "native_index", "label_residuo_JAVARESNORES", "repo_url", "commit", "path",
        "function_name", "class_name", "faulty_code", "fault_free_code", "linked_issue_url",
        "classification", "classification_reason",
    ]
    for ordinal, row in chunk_records(SOURCES["java_local_nonresidual_candidates"], fields):
        classification = clean(row.get("classification")).lower()
        source_label = clean(row.get("label_residuo_JAVARESNORES")).lower()
        if classification == "pre-release":
            residuality, status = "non_residual", "release_relative_classification"
        else:
            residuality, status = "unknown", "candidate_requires_lifecycle_audit"
        fixing = normalize_sha(row.get("commit"))
        repo_url, repo_slug = normalize_repo(row.get("repo_url"))
        yield base_record(
            "java_local_nonresidual_candidates", ordinal, language="java",
            population_role="local_recovery_candidate", cohort_role="expanded_population_candidate",
            residuality=residuality, label_status=status,
            label_evidence=clean(row.get("classification_reason")) or "source classification",
            repo_url=repo_url, repo_slug=repo_slug, project=repo_slug.split("/")[-1] if repo_slug else "",
            fixing_commit_sha=fixing, faulty_revision=f"{fixing}^" if fixing else "",
            faulty_revision_kind="first_parent_ref_unresolved", path=clean(row.get("path")),
            function_name=clean(row.get("function_name")), class_name=clean(row.get("class_name")),
            faulty_code=row.get("faulty_code"), fixed_code=row.get("fault_free_code"),
            issue_url=clean(row.get("linked_issue_url")), native_index=clean(row.get("native_index")),
            source_classification=classification, source_label=source_label,
        )


def java_sample_supplement() -> Iterator[dict[str, Any]]:
    pool_fields = ["repo_url", "commit", "path", "function_name"]
    pool_keys = {
        natural_identity(row.get("repo_url"), row.get("commit"), row.get("path"), row.get("function_name"))
        for _, row in chunk_records(SOURCES["java_local_nonresidual_candidates"], pool_fields)
    }
    fields = [
        "repo_url", "commit", "path", "function_name", "class_name", "faulty_code",
        "fault_free_code", "linked_issue_url", "classification", "classification_reason",
    ]
    kept = 0
    for ordinal, row in chunk_records(SOURCES["java_released_nonresidual_sample"], fields):
        key = natural_identity(row.get("repo_url"), row.get("commit"), row.get("path"), row.get("function_name"))
        if key in pool_keys:
            continue
        kept += 1
        fixing = normalize_sha(row.get("commit"))
        repo_url, repo_slug = normalize_repo(row.get("repo_url"))
        yield base_record(
            "java_released_nonresidual_sample_only", ordinal, language="java",
            population_role="released_sample_supplement", cohort_role="c_cpp_java_paper_population",
            residuality="non_residual", label_status="verified_released_pre_release_sample",
            label_evidence=clean(row.get("classification_reason")) or "released pre-release sample",
            repo_url=repo_url, repo_slug=repo_slug,
            project=repo_slug.split("/")[-1] if repo_slug else "", fixing_commit_sha=fixing,
            faulty_revision=f"{fixing}^" if fixing else "",
            faulty_revision_kind="first_parent_ref_unresolved", path=clean(row.get("path")),
            function_name=clean(row.get("function_name")), class_name=clean(row.get("class_name")),
            faulty_code=row.get("faulty_code"), fixed_code=row.get("fault_free_code"),
            issue_url=clean(row.get("linked_issue_url")),
            source_classification=clean(row.get("classification")).lower(),
        )
    if kept != 948:
        raise AssertionError(f"expected 948 Java released-sample-only rows, found {kept}")


def python_pyresbugs() -> Iterator[dict[str, Any]]:
    fields = [
        "Commit_sha", "Commit_URL", "Diff_patch", "Fault Free Code", "Faulty Code",
        "Fixed_Method", "Project", "Url",
    ]
    frame = pd.read_excel(SOURCES["python_pyresbugs_public"], usecols=fields)
    provenance_fields = [
        "Commit_sha", "Fix_Commit_sha", "Fault Free Code", "Faulty Code", "Project",
        "path", "function_name", "full_name",
    ]
    provenance = pd.read_excel(
        SOURCES["python_pyresbugs_metric_provenance"], usecols=provenance_fields
    )
    provenance_index: dict[tuple[str, str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for item in provenance.to_dict(orient="records"):
        key = (
            clean(item.get("Project")).lower(), normalize_sha(item.get("Fix_Commit_sha")),
            clean(item.get("Faulty Code")), clean(item.get("Fault Free Code")),
        )
        provenance_index[key].append(item)
    for ordinal, row in enumerate(frame.to_dict(orient="records"), start=1):
        repo_url, repo_slug = normalize_repo(row.get("Url"))
        fixing = normalize_sha(row.get("Commit_sha")) or normalize_sha(row.get("Commit_URL"))
        signature = clean(row.get("Fixed_Method"))
        function_name = signature.split("(", 1)[0].strip().removeprefix("def ").strip()
        diff_text = decode_literal_source(row.get("Diff_patch"))
        paths = {
            match.group(1)
            for match in re.finditer(r"(?m)^diff --git a/(.+?) b/(.+?)\s*$", diff_text)
            if match.group(1).endswith(".py") and match.group(1) == match.group(2)
        }
        provenance_key = (
            clean(row.get("Project")).lower(), fixing,
            clean(row.get("Faulty Code")), clean(row.get("Fault Free Code")),
        )
        matches = provenance_index.get(provenance_key, [])
        identities = {
            (
                normalize_sha(item.get("Commit_sha")), clean(item.get("path")),
                clean(item.get("function_name") or item.get("full_name")),
            )
            for item in matches
        }
        if len(identities) == 1:
            explicit_faulty, resolved_path, resolved_function = next(iter(identities))
            enrichment = "exact_metric_provenance_identity_match"
        elif matches:
            explicit_faulty, resolved_path, resolved_function = "", "", function_name
            enrichment = "ambiguous_metric_provenance_identity_match"
        else:
            explicit_faulty, resolved_path, resolved_function = "", "", function_name
            enrichment = "not_in_metric_complete_provenance"
        resolved_class = resolved_function.rsplit(".", 1)[0] if "." in resolved_function else ""
        yield base_record(
            "python_pyresbugs_public", ordinal, language="python", population_role="paper_census",
            cohort_role="python_historical_full_population", residuality="residual",
            label_status="benchmark_membership_with_known_audit_caveats",
            label_evidence="PyResBugs public workbook membership",
            repo_url=repo_url, repo_slug=repo_slug, project=clean(row.get("Project")),
            fixing_commit_sha=fixing,
            faulty_revision=explicit_faulty or (f"{fixing}^" if fixing else ""),
            faulty_revision_kind=("explicit_faulty_sha_from_metric_provenance" if explicit_faulty
                                  else "first_parent_ref_unresolved"),
            identity_enrichment_status=enrichment,
            path=resolved_path or (next(iter(paths)) if len(paths) == 1 else ""),
            path_candidates_json=json.dumps(sorted(paths), ensure_ascii=False),
            function_name=resolved_function, class_name=resolved_class,
            faulty_code=decode_literal_source(row.get("Faulty Code")),
            fixed_code=decode_literal_source(row.get("Fault Free Code")),
        )


def python_historical() -> Iterator[dict[str, Any]]:
    fields = [
        "repo", "commit", "repo_url", "function_name", "class_name", "path", "faulty_code",
        "fault_free_code", "classification",
    ]
    for ordinal, row in chunk_records(SOURCES["python_historical_comparison"], fields):
        classification = clean(row.get("classification")).upper()
        included = classification == "PRE-RELEASE"
        residuality = "non_residual" if included else "unknown"
        status = "release_relative_classification" if included else "excluded_post_release_contamination"
        fixing = normalize_sha(row.get("commit"))
        repo_url, repo_slug = normalize_repo(row.get("repo_url"))
        yield base_record(
            "python_historical_comparison", ordinal, language="python",
            population_role="historical_comparison_population", cohort_role="python_historical_full_population",
            residuality=residuality, label_status=status,
            label_evidence="upstream classification retained before legacy integration",
            included_in_extractable_universe=included,
            repo_url=repo_url, repo_slug=repo_slug, project=clean(row.get("repo")),
            fixing_commit_sha=fixing, faulty_revision=f"{fixing}^" if fixing else "",
            faulty_revision_kind="first_parent_ref_unresolved", path=clean(row.get("path")),
            function_name=clean(row.get("function_name")), class_name=clean(row.get("class_name")),
            faulty_code=row.get("faulty_code"), fixed_code=row.get("fault_free_code"),
            source_classification=classification,
        )


def python_predictor() -> Iterator[dict[str, Any]]:
    path = SOURCES["python_released_predictor"]
    with zipfile.ZipFile(path) as archive, archive.open(PYTHON_PREDICTOR_MEMBER) as handle:
        for ordinal, raw in enumerate(handle, start=1):
            row = json.loads(raw)
            repo_url, repo_slug = normalize_repo(row.get("github_url"))
            code = clean(row.get("code"))
            yield base_record(
                "python_released_predictor", ordinal, language="python",
                population_role="released_model_cohort_view", cohort_role="python_predictor_primary_or_external",
                residuality="residual" if int(row.get("bug_label", 0)) == 1 else "non_residual",
                label_status="released_predictor_label", label_evidence="bug_label in Zenodo predictor artifact",
                included_in_extractable_universe=False,
                repo_url=repo_url, repo_slug=repo_slug, project=clean(row.get("Project")) or (repo_slug.split("/")[-1] if repo_slug else ""),
                faulty_revision=normalize_sha(row.get("commit_sha")),
                faulty_revision_kind="recorded_revision_mixed_source_semantics", path=clean(row.get("path")),
                function_name=clean(row.get("function_name")), faulty_code=code,
                released_split=clean(row.get("split")),
                released_dataset_origin=clean(row.get("dataset_origin")),
                source_classification=clean(row.get("classification")),
                source_label=clean(row.get("label")), native_index=clean(row.get("_line_num")),
            )


def python_bugsinpy_external() -> Iterator[dict[str, Any]]:
    """Materialize the 505-row external cohort as extractable observations.

    The predictor's ``commit_sha`` is mixed-provenance across its two source
    corpora.  For the BugsInPy member, the packaged ``commit`` is the fixing
    commit: direct repository validation shows the packaged faulty snippet at
    its first parent and the packaged fixed snippet at the commit itself.  The
    predictor and BugsInPy members have the same 505-row repo/commit sequence;
    we assert that invariant and use the predictor's normalized path/name.
    """
    path = SOURCES["python_released_predictor"]
    with zipfile.ZipFile(path) as archive:
        predictor_rows = [
            json.loads(raw)
            for raw in archive.read(PYTHON_PREDICTOR_MEMBER).splitlines()
            if json.loads(raw).get("split") == "test"
        ]
        bugsinpy_rows = [json.loads(raw) for raw in archive.read(PYTHON_BUGSINPY_MEMBER).splitlines()]
    if len(predictor_rows) != 505 or len(bugsinpy_rows) != 505:
        raise AssertionError((len(predictor_rows), len(bugsinpy_rows)))
    for ordinal, (predictor, source) in enumerate(zip(predictor_rows, bugsinpy_rows, strict=True), start=1):
        predictor_repo, predictor_slug = normalize_repo(predictor.get("github_url"))
        source_repo, source_slug = normalize_repo(source.get("repo_url"))
        fixing = normalize_sha(source.get("commit"))
        if predictor_slug != source_slug or fixing != normalize_sha(predictor.get("commit_sha")):
            raise AssertionError(f"BugsInPy/predictor identity mismatch at external row {ordinal}")
        classification = clean(source.get("classification")).lower()
        if classification not in {"post-release", "pre-release"}:
            raise AssertionError(f"unexpected BugsInPy classification {classification!r}")
        function_name = clean(predictor.get("function_name") or source.get("Method"))
        class_name = function_name.rsplit(".", 1)[0] if "." in function_name else ""
        yield base_record(
            "python_bugsinpy_external", ordinal, language="python",
            population_role="released_external_cohort",
            cohort_role="python_predictor_external",
            residuality="residual" if classification == "post-release" else "non_residual",
            label_status="released_bugsinpy_classification",
            label_evidence="BugsInPy_classified.jsonl classification in the Zenodo predictor artifact",
            included_in_extractable_universe=True,
            repo_url=predictor_repo or source_repo, repo_slug=predictor_slug or source_slug,
            project=clean(source.get("Project")) or (predictor_slug.split("/")[-1] if predictor_slug else ""),
            fixing_commit_sha=fixing, faulty_revision=f"{fixing}^" if fixing else "",
            faulty_revision_kind="first_parent_ref_unresolved",
            identity_enrichment_status="exact_packaged_external_sequence_match",
            path=clean(predictor.get("path") or source.get("Faulty Code File")),
            function_name=function_name, class_name=class_name,
            faulty_code=decode_literal_source(predictor.get("code") or source.get("Faulty Code")),
            fixed_code=decode_literal_source(predictor.get("Fault Free Code") or source.get("Fault Free Code")),
            native_index=clean(predictor.get("_line_num")), released_split="test",
            released_dataset_origin="bip", source_classification=classification,
            source_label=clean(predictor.get("label")),
        )


GENERATORS = [
    cpp_residual,
    cpp_candidates,
    cpp_sample_supplement,
    java_residual,
    java_candidates,
    java_sample_supplement,
    python_pyresbugs,
    python_historical,
    python_predictor,
    python_bugsinpy_external,
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def main() -> None:
    for path in SOURCES.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    interim = EXPERIMENT / "data/interim"
    coverage = EXPERIMENT / "results/coverage"
    manifests = EXPERIMENT / "manifests"
    for directory in (interim, coverage, manifests):
        directory.mkdir(parents=True, exist_ok=True)

    output = interim / "source_record_ledger.parquet"
    temporary_output = output.with_suffix(".tmp.parquet")
    temporary_output.unlink(missing_ok=True)
    counts: collections.Counter[tuple[str, str, str, str, bool]] = collections.Counter()
    row_ids: set[str] = set()
    writer: pq.ParquetWriter | None = None
    buffer: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal writer, buffer
        if not buffer:
            return
        table = pa.Table.from_pylist(buffer)
        if writer is None:
            writer = pq.ParquetWriter(temporary_output, table.schema, compression="zstd")
        writer.write_table(table)
        buffer = []

    try:
        for generator in GENERATORS:
            for record in generator():
                if record["row_id"] in row_ids:
                    raise AssertionError(f"duplicate row_id: {record['row_id']}")
                row_ids.add(record["row_id"])
                key = (
                    str(record["source_corpus"]), str(record["language"]),
                    str(record["residuality"]), str(record["label_status"]),
                    bool(record["included_in_extractable_universe"]),
                )
                counts[key] += 1
                buffer.append(record)
                if len(buffer) >= 5_000:
                    flush()
        flush()
    finally:
        if writer is not None:
            writer.close()

    if not temporary_output.is_file():
        raise AssertionError("ledger was not written")
    temporary_output.replace(output)

    count_rows = [
        {
            "source_corpus": key[0], "language": key[1], "residuality": key[2],
            "label_status": key[3], "included_in_extractable_universe": key[4], "rows": value,
        }
        for key, value in sorted(counts.items())
    ]
    counts_path = coverage / "source_ledger_counts.csv"
    pd.DataFrame(count_rows).to_csv(counts_path, index=False)

    metadata = pq.read_metadata(output)
    if metadata.num_rows != len(row_ids):
        raise AssertionError((metadata.num_rows, len(row_ids)))

    manifest = {
        "stage": "01_source_record_ledger",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": rel(SCRIPT),
        "generated_by_sha256": sha256_file(SCRIPT),
        "inputs": {
            name: {"path": rel(path), "size": path.stat().st_size, "sha256": sha256_file(path)}
            for name, path in SOURCES.items()
        },
        "python_predictor_archive_member": PYTHON_PREDICTOR_MEMBER,
        "python_bugsinpy_archive_member": PYTHON_BUGSINPY_MEMBER,
        "outputs": {
            "ledger": {"path": rel(output), "rows": metadata.num_rows, "columns": metadata.num_columns,
                       "size": output.stat().st_size, "sha256": sha256_file(output)},
            "counts": {"path": rel(counts_path), "sha256": sha256_file(counts_path)},
        },
        "invariants": {
            "unique_row_ids": len(row_ids) == metadata.num_rows,
            "all_source_rows_preserved": True,
            "unknown_candidate_labels_not_coerced": True,
            "python_post_release_comparison_rows_excluded_from_extractable_universe": True,
            "released_predictor_rows_are_a_view_not_duplicate_population_members": True,
        },
        "notes": [
            "This ledger preserves local recovery candidates and does not claim they are the missing exact DSN census rows.",
            "C/C++ blank candidate labels and Java unknown classifications require the lifecycle audit before final inclusion.",
            "Faulty refs expressed as fixing_sha^ are unresolved until repository materialization records the full parent SHA.",
            "The predictor cohort is retained for exact downstream membership linkage but is not counted twice in the extractable universe.",
        ],
    }
    manifest_path = manifests / "01_source_record_ledger.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"rows": metadata.num_rows, "output": rel(output), "counts": count_rows}, indent=2))


if __name__ == "__main__":
    main()
