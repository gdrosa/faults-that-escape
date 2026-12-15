#!/usr/bin/env python3
"""Fail-closed, read-only post-assembly validation of final metric datasets.

``preflight`` verifies that the final assembly is complete and that its
configuration, contracts, inputs, outputs, generators, and nested artifact
descriptors still match their SHA-256 bindings.  It never opens a Parquet
dataset.  ``validate`` first requires that preflight to pass, then streams all
configured final Parquet views and validates keys, status/value consistency,
language applicability, provenance maps, repair maps, and leakage-safe
predictor allowlists.  The only files this program writes are its own report
and report manifest.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import numbers
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pyarrow.parquet as pq
import yaml


SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
WORKSPACE = SCRIPT.parents[4]
DEFAULT_POLICY = EXPERIMENT / "config/final_dataset_validation.yaml"
VALIDATOR_ID = "final-dataset-status-provenance-validator"
VALIDATOR_VERSION = "1.1.0"

MANDATORY_ASSEMBLY_PROVENANCE_INVARIANTS = {
    "reviewed_custom_source_provenance_verified": True,
    "end_to_end_custom_metric_provenance_verified": True,
    "released_numeric_metrics_used": False,
    "understand_used": False,
}

HASH_KEYS = ("sha256", "output_sha256", "output_parquet_sha256")
STATUS_MAP_COLUMNS = {
    "metric_status_map", "repair_metric_status_map", "entropy_repair_status_map",
}


class ValidationFailure(RuntimeError):
    """A final validation prerequisite or invariant failed."""


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id_hash(values: Iterable[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(values)) + "\n").encode("utf-8")).hexdigest()


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if value != value:
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.casefold() in {"nan", "none", "null", "<na>"} else text


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValidationFailure(f"YAML document is not a mapping: {path}")
    return value


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValidationFailure(f"JSON document is not a mapping: {path}")
    return value


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def path_candidates(value: Any, *, root: Path, owner: Path | None = None) -> list[Path]:
    text = clean(value)
    if not text or "://" in text:
        return []
    path = Path(text)
    if path.is_absolute():
        return [path.resolve()]
    bases = [owner.parent if owner else None, root, WORKSPACE, Path.cwd()]
    result: list[Path] = []
    for base in bases:
        if base is None:
            continue
        candidate = (base / path).resolve()
        if candidate not in result:
            result.append(candidate)
    return result


def declared_path_matches(
    value: Any, target: Path, *, root: Path, owner: Path | None = None,
) -> bool:
    expected = target.resolve()
    if expected in path_candidates(value, root=root, owner=owner):
        return True
    normalized = clean(value).replace("\\", "/").lstrip("./")
    return bool(normalized and expected.as_posix().endswith("/" + normalized))


def iter_mappings(value: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from iter_mappings(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_mappings(child)


def descriptor_hash(value: Mapping[str, Any]) -> str:
    return next((clean(value.get(key)) for key in HASH_KEYS if clean(value.get(key))), "")


def artifact_descriptor(
    manifest: Mapping[str, Any], target: Path, *, root: Path, owner: Path,
) -> Mapping[str, Any] | None:
    for mapping in iter_mappings(manifest):
        for key in ("path", "output", "output_parquet", "artifact", "row_output"):
            if declared_path_matches(mapping.get(key), target, root=root, owner=owner):
                return mapping
    return None


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(dict(value), handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass
class Problems:
    maximum: int = 200
    total: int = 0
    retained: list[dict[str, Any]] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)

    def add(
        self, code: str, detail: str, *, dataset: str = "", row_key: str = "",
        column: str = "", path: str = "",
    ) -> None:
        self.total += 1
        self.counts[code] += 1
        if len(self.retained) < self.maximum:
            self.retained.append({
                "code": code, "detail": detail, "dataset": dataset,
                "row_key": row_key, "column": column, "path": path,
            })

    def summary(self) -> dict[str, Any]:
        return {
            "error_count": self.total,
            "retained_error_count": len(self.retained),
            "error_counts_by_code": dict(sorted(self.counts.items())),
            "errors": self.retained,
        }


@dataclass(frozen=True)
class Context:
    policy_path: Path
    policy: dict[str, Any]
    root: Path
    assembly_config_path: Path
    assembly_config: dict[str, Any]
    assembly_manifest_path: Path
    union_path: Path
    union: dict[str, Any]
    pipeline_path: Path
    analysis_path: Path
    analysis: dict[str, Any]


def load_context(policy_path: Path) -> Context:
    policy_path = policy_path.resolve()
    policy = load_yaml(policy_path)
    if int(policy.get("schema_version", 0)) != 1:
        raise ValidationFailure("unsupported final dataset validation policy schema")
    root = policy_path.parent.parent.resolve()
    assembly_config_path = resolve(root, policy["assembly"]["configuration"])
    assembly_config = load_yaml(assembly_config_path)
    assembly_manifest_path = resolve(root, policy["assembly"]["manifest"])
    contracts = policy["contracts"]
    union_path = resolve(root, contracts["metric_union"])
    pipeline_path = resolve(root, contracts["metric_pipeline"])
    analysis_path = resolve(root, contracts["analysis_protocol"])
    return Context(
        policy_path, policy, root, assembly_config_path, assembly_config,
        assembly_manifest_path, union_path, load_yaml(union_path), pipeline_path,
        analysis_path, load_yaml(analysis_path),
    )


def expected_output_path(context: Context, output_key: str) -> Path:
    try:
        value = context.assembly_config["outputs"][output_key]
    except KeyError as exc:
        raise ValidationFailure(f"assembly config has no output {output_key!r}") from exc
    return resolve(context.root, value)


def add_hash_check(
    problems: Problems, *, code: str, path: Path, expected: str, label: str,
) -> str:
    if not path.is_file():
        problems.add(code + "_missing", f"{label} is absent", path=str(path))
        return ""
    observed = sha256_file(path)
    if observed != clean(expected):
        problems.add(
            code + "_hash_mismatch",
            f"{label} SHA-256 differs: declared={clean(expected)}, observed={observed}",
            path=str(path),
        )
    return observed


def verify_generator(
    manifest: Mapping[str, Any], manifest_path: Path, context: Context,
    problems: Problems, label: str,
) -> None:
    generated_by = clean(manifest.get("generated_by"))
    expected = clean(manifest.get("generated_by_sha256"))
    if not generated_by and not expected:
        return
    if not generated_by or not expected:
        problems.add(
            "generator_binding_incomplete", f"{label} has an incomplete generator binding",
            path=str(manifest_path),
        )
        return
    candidates = path_candidates(generated_by, root=context.root, owner=manifest_path)
    generator = next((candidate for candidate in candidates if candidate.is_file()), None)
    if generator is None:
        problems.add(
            "generator_missing", f"{label} generator is absent: {generated_by}",
            path=str(manifest_path),
        )
        return
    add_hash_check(
        problems, code="generator", path=generator, expected=expected,
        label=f"{label} generator",
    )


def verify_nested_descriptors(
    manifest: Mapping[str, Any], manifest_path: Path, context: Context,
    problems: Problems, verified: dict[str, dict[str, Any]],
) -> None:
    for mapping in iter_mappings(manifest):
        declared_hash = descriptor_hash(mapping)
        declared_path = clean(mapping.get("path"))
        if not declared_path or not declared_hash:
            continue
        candidates = path_candidates(declared_path, root=context.root, owner=manifest_path)
        if not candidates:
            # Remote URI descriptors can carry checksums as provenance, but
            # are not local files in the post-assembly artifact chain.
            continue
        target = next((candidate for candidate in candidates if candidate.is_file()), None)
        if target is None:
            problems.add(
                "nested_artifact_missing",
                f"manifest-bound artifact is absent: {declared_path}",
                path=str(manifest_path),
            )
            continue
        key = str(target)
        if key in verified:
            if verified[key]["declared_sha256"] != declared_hash:
                problems.add(
                    "conflicting_declared_hash",
                    f"the same artifact has conflicting declared hashes: {declared_path}",
                    path=str(manifest_path),
                )
            continue
        observed = sha256_file(target)
        verified[key] = {
            "path": key, "declared_sha256": declared_hash, "observed_sha256": observed,
            "source_manifest": str(manifest_path),
        }
        if observed != declared_hash:
            problems.add(
                "nested_artifact_hash_mismatch",
                f"nested artifact SHA-256 differs: {declared_path}", path=str(manifest_path),
            )


def preflight(policy_path: Path, *, maximum_errors: int | None = None) -> dict[str, Any]:
    context = load_context(policy_path)
    maximum = maximum_errors or int(context.policy["reports"]["maximum_retained_errors"])
    problems = Problems(maximum)
    report: dict[str, Any] = {
        "schema_version": 1, "validator_id": VALIDATOR_ID,
        "validator_version": VALIDATOR_VERSION, "stage": "final_dataset_validation_preflight",
        "created_at_utc": utcnow(), "policy": {
            "path": str(context.policy_path), "sha256": sha256_file(context.policy_path),
        },
        "datasets_opened": False, "understand_used": False,
        "released_numeric_metrics_read": False,
    }
    required_files = {
        "assembly_configuration": context.assembly_config_path,
        "metric_union": context.union_path,
        "metric_pipeline": context.pipeline_path,
        "analysis_protocol": context.analysis_path,
        "assembly_manifest": context.assembly_manifest_path,
    }
    for label, path in required_files.items():
        if not path.is_file():
            problems.add("prerequisite_missing", f"{label} is absent", path=str(path))
    if not context.assembly_manifest_path.is_file():
        report.update({
            "ready_to_validate": False, "blocked_reason": "assembly_manifest_absent",
            **problems.summary(),
        })
        return report

    assembly = load_json(context.assembly_manifest_path)
    required = context.policy["assembly"]
    if assembly.get("stage") != required["required_stage"]:
        problems.add("assembly_stage_mismatch", f"found {assembly.get('stage')!r}")
    if required.get("required_complete") and assembly.get("complete") is not True:
        problems.add("assembly_incomplete", "final assembly manifest is not complete")
    if assembly.get("complete") is not True:
        report.update({
            "ready_to_validate": False, "blocked_reason": "assembly_incomplete",
            "assembly_manifest": {
                "path": str(context.assembly_manifest_path),
                "sha256": sha256_file(context.assembly_manifest_path),
                "complete": assembly.get("complete"),
            },
            **problems.summary(),
        })
        return report

    configured_invariants = dict(required.get("required_invariants", {}))
    for key, expected in MANDATORY_ASSEMBLY_PROVENANCE_INVARIANTS.items():
        if key in configured_invariants and configured_invariants[key] is not expected:
            problems.add(
                "validation_policy_weakens_provenance_gate",
                f"validation policy requires {key!r}={configured_invariants[key]!r}, "
                f"but the mandatory value is {expected!r}",
            )
    required_invariants = {
        **configured_invariants, **MANDATORY_ASSEMBLY_PROVENANCE_INVARIANTS,
    }
    for key, expected in required_invariants.items():
        observed = assembly.get("invariants", {}).get(key)
        if observed != expected:
            problems.add(
                "assembly_invariant_mismatch",
                f"assembly invariant {key!r}: expected {expected!r}, observed {observed!r}",
            )
    aggregate = assembly.get("end_to_end_metric_provenance")
    required_families = {"source", "project", "process", "entropy", "issue"}
    if not isinstance(aggregate, Mapping):
        problems.add(
            "end_to_end_provenance_attestation_missing",
            "assembly manifest has no end-to-end metric provenance attestation",
        )
    else:
        family_verified = aggregate.get("family_verified", {})
        aggregate_ok = bool(
            aggregate.get("required") is True
            and aggregate.get("verified") is True
            and isinstance(family_verified, Mapping)
            and set(family_verified) == required_families
            and all(family_verified.get(name) is True for name in required_families)
            and aggregate.get("released_numeric_metrics_used") is False
            and aggregate.get("understand_used") is False
        )
        if not aggregate_ok:
            problems.add(
                "end_to_end_provenance_attestation_invalid",
                "assembly end-to-end provenance does not verify every custom metric family",
            )
    configuration = assembly.get("configuration", {})
    if not declared_path_matches(
        configuration.get("path"), context.assembly_config_path,
        root=context.root, owner=context.assembly_manifest_path,
    ):
        problems.add("assembly_configuration_path_mismatch", "assembly configuration path differs")
    add_hash_check(
        problems, code="assembly_configuration", path=context.assembly_config_path,
        expected=clean(configuration.get("sha256")), label="assembly configuration",
    )
    contract_checks = {
        "paper_metric_union_sha256": context.union_path,
        "metric_pipeline_artifacts_sha256": context.pipeline_path,
    }
    for key, path in contract_checks.items():
        add_hash_check(
            problems, code="assembly_contract", path=path,
            expected=clean(assembly.get("contracts", {}).get(key)), label=key,
        )
    verify_generator(assembly, context.assembly_manifest_path, context, problems, "assembly")

    analysis_union = context.analysis.get("authoritative_inputs", {}).get("metric_union", {})
    if not declared_path_matches(
        analysis_union.get("path"), context.union_path, root=context.root,
        owner=context.analysis_path,
    ):
        problems.add("analysis_metric_union_path_mismatch", "analysis metric-union path differs")
    add_hash_check(
        problems, code="analysis_metric_union", path=context.union_path,
        expected=clean(analysis_union.get("sha256")), label="analysis metric union",
    )

    verified: dict[str, dict[str, Any]] = {}
    output_records: dict[str, Any] = {}
    for name, spec in context.policy.get("datasets", {}).items():
        output_key = clean(spec.get("output_key"))
        try:
            target = expected_output_path(context, output_key)
        except ValidationFailure as exc:
            problems.add("output_contract_missing", str(exc), dataset=str(name))
            continue
        descriptor = assembly.get("outputs", {}).get(output_key)
        if not isinstance(descriptor, Mapping):
            problems.add(
                "assembly_output_descriptor_missing", f"assembly output {output_key!r} is absent",
                dataset=str(name), path=str(target),
            )
            continue
        if not declared_path_matches(
            descriptor.get("path"), target, root=context.root,
            owner=context.assembly_manifest_path,
        ):
            problems.add(
                "assembly_output_path_mismatch", f"assembly output {output_key!r} path differs",
                dataset=str(name), path=str(target),
            )
        observed_hash = add_hash_check(
            problems, code="assembly_output", path=target,
            expected=descriptor_hash(descriptor), label=f"assembly output {output_key}",
        )
        expected_from = clean(spec.get("expected_rows_from"))
        expected_rows = (
            int(context.assembly_config["population_snapshot"][expected_from])
            if expected_from else None
        )
        declared_rows = descriptor.get("rows")
        if expected_rows is not None and (
            declared_rows is None or int(declared_rows) != expected_rows
        ):
            problems.add(
                "assembly_output_row_count_mismatch",
                f"{output_key}: expected {expected_rows}, declared {declared_rows}",
                dataset=str(name), path=str(target),
            )
        output_records[str(name)] = {
            "output_key": output_key, "path": str(target),
            "sha256": observed_hash, "declared_rows": declared_rows,
            "expected_rows": expected_rows,
        }

    input_records: dict[str, Any] = {}
    for name, raw_spec in context.assembly_config.get("inputs", {}).items():
        spec = dict(raw_spec)
        target = resolve(context.root, spec["path"])
        descriptor = assembly.get("inputs", {}).get(name)
        if not isinstance(descriptor, Mapping):
            problems.add(
                "assembly_input_descriptor_missing", f"assembly input {name!r} is absent",
                path=str(target),
            )
            continue
        if not declared_path_matches(
            descriptor.get("path"), target, root=context.root,
            owner=context.assembly_manifest_path,
        ):
            problems.add("assembly_input_path_mismatch", f"assembly input {name!r} path differs")
        observed = add_hash_check(
            problems, code="assembly_input", path=target,
            expected=descriptor_hash(descriptor), label=f"assembly input {name}",
        )
        record: dict[str, Any] = {"path": str(target), "sha256": observed}
        manifest_value = clean(spec.get("manifest"))
        if manifest_value:
            manifest_path = resolve(context.root, manifest_value)
            record["manifest_path"] = str(manifest_path)
            if not manifest_path.is_file():
                problems.add(
                    "upstream_manifest_missing", f"input {name!r} manifest is absent",
                    path=str(manifest_path),
                )
            else:
                upstream = load_json(manifest_path)
                record["manifest_sha256"] = sha256_file(manifest_path)
                if spec.get("manifest_complete_required") and upstream.get("complete") is not True:
                    problems.add(
                        "upstream_manifest_incomplete", f"input {name!r} manifest is incomplete",
                        path=str(manifest_path),
                    )
                upstream_descriptor = artifact_descriptor(
                    upstream, target, root=context.root, owner=manifest_path
                )
                if upstream_descriptor is None:
                    problems.add(
                        "upstream_artifact_descriptor_missing",
                        f"input {name!r} manifest does not bind its artifact", path=str(manifest_path),
                    )
                elif descriptor_hash(upstream_descriptor) != observed:
                    problems.add(
                        "upstream_artifact_hash_mismatch",
                        f"input {name!r} upstream hash does not match assembly input",
                        path=str(manifest_path),
                    )
                if context.policy["manifest_chain"].get("verify_generator_hashes_when_resolvable"):
                    verify_generator(upstream, manifest_path, context, problems, f"input {name}")
                if context.policy["manifest_chain"].get("verify_nested_path_sha256_descriptors"):
                    verify_nested_descriptors(
                        upstream, manifest_path, context, problems, verified
                    )
        input_records[str(name)] = record

    if context.policy["manifest_chain"].get("verify_nested_path_sha256_descriptors"):
        verify_nested_descriptors(
            assembly, context.assembly_manifest_path, context, problems, verified
        )
    report.update({
        "assembly_manifest": {
            "path": str(context.assembly_manifest_path),
            "sha256": sha256_file(context.assembly_manifest_path), "complete": True,
        },
        "contracts": {
            "assembly_configuration_sha256": sha256_file(context.assembly_config_path),
            "metric_union_sha256": sha256_file(context.union_path),
            "metric_pipeline_sha256": sha256_file(context.pipeline_path),
            "analysis_protocol_sha256": sha256_file(context.analysis_path),
        },
        "outputs": output_records, "inputs": input_records,
        "nested_artifacts_verified": list(verified.values()),
        "ready_to_validate": problems.total == 0,
        "blocked_reason": "" if problems.total == 0 else "manifest_or_artifact_chain_failed",
        **problems.summary(),
    })
    return report


def metric_inventory(union: Mapping[str, Any]) -> tuple[list[str], dict[str, dict[str, Any]]]:
    metrics = union.get("metrics", [])
    names = [clean(item.get("id")) for item in metrics]
    if not names or len(names) != len(set(names)) or any(not name for name in names):
        raise ValidationFailure("metric union has missing or duplicate IDs")
    return names, {clean(item["id"]): dict(item) for item in metrics}


def resolve_metric_sets(
    analysis: Mapping[str, Any], metric_names: Sequence[str], problems: Problems,
) -> dict[str, list[str]]:
    definitions = analysis.get("metric_sets", {})
    pseudo = {
        "all_pre_outcome_union": [name for name in metric_names if not name.startswith("issue_")]
    }
    resolved: dict[str, list[str]] = {}
    active: set[str] = set()

    def one(name: str) -> list[str]:
        if name in resolved:
            return resolved[name]
        if name in pseudo:
            return list(pseudo[name])
        definition = definitions.get(name)
        if not isinstance(definition, Mapping):
            problems.add("feature_set_missing", f"feature set {name!r} is not declared")
            return []
        if name in active:
            problems.add("feature_set_cycle", f"feature set {name!r} is cyclic")
            return []
        active.add(name)
        if isinstance(definition.get("metrics"), list):
            values = [clean(item) for item in definition["metrics"]]
        else:
            derive = definition.get("derive", {})
            values = one(clean(derive.get("from")))
            excluded = set(map(clean, derive.get("exclude", []))) | set(
                map(clean, derive.get("remove", []))
            )
            values = [value for value in values if value not in excluded]
            values.extend(map(clean, derive.get("add", [])))
        active.remove(name)
        values = list(dict.fromkeys(values))
        expected = definition.get("expected_count")
        if expected is not None and len(values) != int(expected):
            problems.add(
                "feature_set_count_mismatch",
                f"{name}: expected {expected}, resolved {len(values)}",
            )
        unknown = sorted(set(values) - set(metric_names))
        if unknown:
            problems.add("feature_set_unknown_metric", f"{name}: unknown metrics {unknown}")
        resolved[name] = values
        return values

    for name in definitions:
        one(clean(name))
    return resolved


def forbidden_feature_reason(name: str, policy: Mapping[str, Any]) -> str:
    if name in set(map(clean, policy.get("forbidden_exact", []))):
        return "forbidden_exact"
    if any(name.startswith(clean(value)) for value in policy.get("forbidden_prefixes", [])):
        return "forbidden_prefix"
    if any(name.endswith(clean(value)) for value in policy.get("forbidden_suffixes", [])):
        return "forbidden_suffix"
    lowered = name.casefold()
    if any(clean(value).casefold() in lowered for value in policy.get("forbidden_substrings", [])):
        return "forbidden_substring"
    return ""


def validate_feature_allowlists(
    context: Context, metric_names: Sequence[str], metric_defs: Mapping[str, Mapping[str, Any]],
    problems: Problems,
) -> dict[str, Any]:
    analysis = context.analysis
    resolved = resolve_metric_sets(analysis, metric_names, problems)
    admissibility = analysis.get("predictor_admissibility", {})
    scenarios = analysis.get("prediction", {}).get("scenarios", {})
    used: dict[str, list[str]] = {}
    python_only = {
        name for name, definition in metric_defs.items()
        if set(map(clean, definition.get("languages", []))) == {"python"}
    }
    for scenario, spec in scenarios.items():
        declarations: list[tuple[str, str, set[str]]] = []
        set_name = clean(spec.get("feature_set"))
        if set_name:
            language_tokens = set(map(clean, spec.get("languages", []))) | set(
                map(clean, spec.get("held_out_languages", []))
            )
            declarations.append((str(scenario), set_name, language_tokens))
        feature_sets = spec.get("feature_sets")
        if isinstance(feature_sets, Mapping):
            for language_group, raw_name in feature_sets.items():
                declarations.append((
                    f"{scenario}:{clean(language_group)}", clean(raw_name),
                    {clean(language_group)},
                ))
        if not declarations:
            problems.add(
                "scenario_feature_allowlist_missing",
                f"prediction scenario {scenario!r} declares neither feature_set nor feature_sets",
            )
            continue
        for scenario_key, declared_set, language_tokens in declarations:
            if declared_set not in resolved:
                problems.add(
                    "scenario_feature_set_missing",
                    f"scenario {scenario_key!r} refers to undeclared feature set {declared_set!r}",
                )
                values: list[str] = []
            else:
                values = resolved[declared_set]
            used[scenario_key] = values
            for feature in values:
                reason = forbidden_feature_reason(feature, admissibility)
                if feature not in metric_names or reason:
                    problems.add(
                        "predictor_feature_leakage",
                        f"scenario {scenario_key!r} includes inadmissible feature {feature!r}: "
                        f"{reason or 'not_metric'}",
                        column=feature,
                    )
            cross_language = bool(language_tokens & {"c", "cpp", "c_cpp", "java"})
            leaked_python = sorted(set(values) & python_only) if cross_language else []
            if leaked_python:
                problems.add(
                    "python_only_cross_language_feature",
                    f"scenario {scenario_key!r} includes Python-only metrics {leaked_python}",
                )
    for mapping in iter_mappings(analysis.get("prediction", {})):
        for key in ("features", "feature_columns", "feature_allowlist", "feature_list"):
            values = mapping.get(key)
            if not isinstance(values, list):
                continue
            for raw in values:
                feature = clean(raw)
                reason = forbidden_feature_reason(feature, admissibility)
                if feature not in metric_names or reason:
                    problems.add(
                        "predictor_feature_leakage",
                        f"explicit {key} includes inadmissible feature {feature!r}: "
                        f"{reason or 'not_metric'}",
                        column=feature,
                    )
    accepted = set(map(clean, analysis.get("row_eligibility", {}).get(
        "metric_statuses_accepted", []
    )))
    exact = set(map(clean, context.policy["status_value_policy"]["exact_value_statuses"]))
    if not accepted <= exact:
        problems.add(
            "predictor_status_policy_drift",
            f"analysis accepts statuses outside exact-value policy: {sorted(accepted - exact)}",
        )
    return {
        "resolved_metric_sets": {
            name: {"count": len(values), "sha256": stable_id_hash(values)}
            for name, values in sorted(resolved.items())
        },
        "scenario_feature_sets": {
            scenario: {"count": len(values), "sha256": stable_id_hash(values)}
            for scenario, values in sorted(used.items())
        },
        "python_only_metrics": sorted(python_only),
    }


def parse_status_map(value: Any) -> dict[str, str] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, Mapping):
        return None
    return {clean(key): clean(status) for key, status in value.items()}


def is_null(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = value != value
        return bool(result) if isinstance(result, (bool, type(True))) else False
    except (TypeError, ValueError):
        return False


def is_numeric(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, type(True)))


@dataclass(frozen=True)
class ValueStatusPolicy:
    exact: frozenset[str]
    partial: frozenset[str]
    partial_patterns: tuple[re.Pattern[str], ...]
    forbidden_exact: frozenset[str]
    forbidden_patterns: tuple[re.Pattern[str], ...]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ValueStatusPolicy":
        return cls(
            frozenset(map(clean, value.get("exact_value_statuses", []))),
            frozenset(map(clean, value.get("explicitly_partial_value_statuses", []))),
            tuple(re.compile(clean(item)) for item in value.get(
                "explicitly_partial_value_status_regex", []
            )),
            frozenset(map(clean, value.get("forbidden_status_exact", []))),
            tuple(re.compile(clean(item)) for item in value.get("forbidden_status_regex", [])),
        )

    def value_allowed(self, status: str) -> bool:
        return (
            status in self.exact or status in self.partial
            or any(pattern.search(status) for pattern in self.partial_patterns)
        )

    def forbidden(self, status: str) -> bool:
        return (
            not status or status in self.forbidden_exact
            or any(pattern.search(status) for pattern in self.forbidden_patterns)
        )


def validate_value_status(
    value: Any, status: str, policy: ValueStatusPolicy, problems: Problems,
    *, dataset: str, row_key: str, column: str,
) -> None:
    if policy.forbidden(status):
        problems.add(
            "forbidden_metric_status", f"forbidden/empty status {status!r}",
            dataset=dataset, row_key=row_key, column=column,
        )
    allowed = policy.value_allowed(status)
    null = is_null(value)
    if null and allowed:
        problems.add(
            "value_status_ok_null", f"value-producing status {status!r} has null value",
            dataset=dataset, row_key=row_key, column=column,
        )
        return
    if not null and not allowed:
        problems.add(
            "value_status_failure_numeric",
            f"non-null value is paired with null/failure status {status!r}",
            dataset=dataset, row_key=row_key, column=column,
        )
    if not null and not is_numeric(value):
        problems.add(
            "metric_value_not_numeric", f"metric value has type {type(value).__name__}",
            dataset=dataset, row_key=row_key, column=column,
        )
    elif not null and not math.isfinite(float(value)):
        problems.add(
            "metric_value_nonfinite", f"metric value is non-finite: {value!r}",
            dataset=dataset, row_key=row_key, column=column,
        )


def scan_scalar_statuses(
    row: Mapping[str, Any], policy: ValueStatusPolicy, problems: Problems,
    *, dataset: str, row_key: str,
) -> None:
    for column, raw in row.items():
        if column in STATUS_MAP_COLUMNS or not column.endswith("_status"):
            continue
        status = clean(raw)
        if status and policy.forbidden(status):
            problems.add(
                "forbidden_row_status", f"forbidden row status {status!r}",
                dataset=dataset, row_key=row_key, column=column,
            )


def validate_metric_record(
    row: Mapping[str, Any], *, dataset: str, key_column: str,
    metric_names: Sequence[str], metric_defs: Mapping[str, Mapping[str, Any]],
    policy: ValueStatusPolicy, non_python_status: str, problems: Problems,
    status_counts: Counter[str], value_counts: Counter[str],
) -> None:
    row_key = clean(row.get(key_column))
    statuses = parse_status_map(row.get("metric_status_map"))
    if statuses is None:
        problems.add(
            "metric_status_map_invalid", "metric_status_map is not valid JSON/object",
            dataset=dataset, row_key=row_key, column="metric_status_map",
        )
        return
    if set(statuses) != set(metric_names):
        problems.add(
            "metric_status_map_key_drift",
            f"missing={sorted(set(metric_names)-set(statuses))[:10]}, "
            f"extra={sorted(set(statuses)-set(metric_names))[:10]}",
            dataset=dataset, row_key=row_key, column="metric_status_map",
        )
    provenance = parse_status_map(row.get("metric_provenance_map"))
    if provenance is None or set(provenance) != set(metric_names) or any(
        not value for value in (provenance or {}).values()
    ):
        problems.add(
            "metric_provenance_map_invalid",
            "metric_provenance_map must have every metric key and nonempty providers",
            dataset=dataset, row_key=row_key, column="metric_provenance_map",
        )
    elif any(
        "released" in value.casefold() or "understand" in value.casefold()
        for value in provenance.values()
    ):
        problems.add(
            "forbidden_metric_provenance",
            "metric provenance refers to released numeric values or Understand",
            dataset=dataset, row_key=row_key, column="metric_provenance_map",
        )
    language = clean(row.get("language")).lower()
    for metric in metric_names:
        if metric not in row or metric not in statuses:
            continue
        status, value = statuses[metric], row.get(metric)
        status_counts[status] += 1
        value_counts["non_null" if not is_null(value) else "null"] += 1
        validate_value_status(
            value, status, policy, problems, dataset=dataset, row_key=row_key, column=metric
        )
        languages = set(map(clean, metric_defs[metric].get("languages", [])))
        if languages == {"python"} and language != "python":
            if not is_null(value) or status != non_python_status:
                problems.add(
                    "python_only_metric_on_non_python_row",
                    f"{metric} must be null/{non_python_status} for language {language!r}",
                    dataset=dataset, row_key=row_key, column=metric,
                )
    scan_scalar_statuses(row, policy, problems, dataset=dataset, row_key=row_key)


def repair_columns(union: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    bases = list(map(clean, union.get("repair_protocol", {}).get("base_metric_ids", [])))
    columns = [
        pattern.format(metric=metric) for metric in bases
        for pattern in ("{metric}_faulty", "{metric}_fixed", "delta_{metric}_signed",
                        "delta_{metric}_absolute")
    ]
    return bases, columns


def validate_repair_record(
    row: Mapping[str, Any], *, dataset: str, key_column: str, repair_names: Sequence[str],
    policy: ValueStatusPolicy, problems: Problems, status_counts: Counter[str],
    value_counts: Counter[str],
) -> None:
    row_key = clean(row.get(key_column))
    statuses = parse_status_map(row.get("repair_metric_status_map"))
    if statuses is None or set(statuses) != set(repair_names):
        problems.add(
            "repair_status_map_key_drift",
            "repair_metric_status_map is invalid or does not have the exact repair schema",
            dataset=dataset, row_key=row_key, column="repair_metric_status_map",
        )
    else:
        for metric in repair_names:
            status, value = statuses[metric], row.get(metric)
            status_counts[status] += 1
            value_counts["non_null" if not is_null(value) else "null"] += 1
            validate_value_status(
                value, status, policy, problems, dataset=dataset,
                row_key=row_key, column=metric,
            )
    entropy_names = (
        "entropy_faulty", "entropy_fixed", "delta_entropy_signed", "delta_entropy_absolute",
    )
    entropy_statuses = parse_status_map(row.get("entropy_repair_status_map"))
    if entropy_statuses is None or set(entropy_statuses) != set(entropy_names):
        problems.add(
            "entropy_repair_status_map_key_drift",
            "entropy_repair_status_map is invalid or incomplete",
            dataset=dataset, row_key=row_key, column="entropy_repair_status_map",
        )
    else:
        for metric in entropy_names:
            validate_value_status(
                row.get(metric), entropy_statuses[metric], policy, problems,
                dataset=dataset, row_key=row_key, column=metric,
            )
    scan_scalar_statuses(row, policy, problems, dataset=dataset, row_key=row_key)


def validate_dataset(
    name: str, spec: Mapping[str, Any], path: Path, *, metric_names: Sequence[str],
    metric_defs: Mapping[str, Mapping[str, Any]], repair_names: Sequence[str],
    metric_policy: ValueStatusPolicy, repair_policy: ValueStatusPolicy,
    non_python_status: str, maximum_errors: int,
) -> tuple[dict[str, Any], set[str], Problems]:
    problems = Problems(maximum_errors)
    key_column, role = clean(spec.get("key")), clean(spec.get("role"))
    parquet = pq.ParquetFile(path)
    schema_names = set(parquet.schema_arrow.names)
    common = {key_column, "language"}
    if role.startswith("metric_"):
        required = common | set(metric_names) | {"metric_status_map", "metric_provenance_map"}
    elif role.startswith("repair_"):
        required = common | set(repair_names) | {
            "repair_metric_status_map", "entropy_repair_status_map", "entropy_faulty",
            "entropy_fixed", "delta_entropy_signed", "delta_entropy_absolute",
        }
    else:
        required = common
    missing = sorted(required - schema_names)
    if missing:
        problems.add(
            "dataset_schema_missing_columns", f"missing required columns: {missing[:30]}",
            dataset=name, path=str(path),
        )
        return ({
            "path": str(path), "rows": parquet.metadata.num_rows,
            "columns": len(schema_names), "key": key_column,
        }, set(), problems)
    status_columns = {
        column for column in schema_names
        if column.endswith("_status") and column not in STATUS_MAP_COLUMNS
    }
    columns = sorted(required | status_columns)
    keys: set[str] = set()
    duplicates = 0
    blank_keys = 0
    languages: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    value_counts: Counter[str] = Counter()
    row_count = 0
    for batch in parquet.iter_batches(columns=columns, batch_size=2048):
        for row in batch.to_pylist():
            row_count += 1
            key = clean(row.get(key_column))
            if not key:
                blank_keys += 1
                problems.add(
                    "blank_dataset_key", "dataset key is blank", dataset=name,
                    column=key_column,
                )
            elif key in keys:
                duplicates += 1
                problems.add(
                    "duplicate_dataset_key", "dataset key is duplicated", dataset=name,
                    row_key=key, column=key_column,
                )
            else:
                keys.add(key)
            language = clean(row.get("language")).lower()
            languages[language] += 1
            if role.startswith("metric_"):
                validate_metric_record(
                    row, dataset=name, key_column=key_column, metric_names=metric_names,
                    metric_defs=metric_defs, policy=metric_policy,
                    non_python_status=non_python_status, problems=problems,
                    status_counts=status_counts, value_counts=value_counts,
                )
            elif role.startswith("repair_"):
                validate_repair_record(
                    row, dataset=name, key_column=key_column, repair_names=repair_names,
                    policy=repair_policy, problems=problems, status_counts=status_counts,
                    value_counts=value_counts,
                )
    allowed_languages = set(map(clean, spec.get("languages", [])))
    unexpected = sorted(set(languages) - allowed_languages) if allowed_languages else []
    if unexpected:
        problems.add(
            "language_view_drift",
            f"expected languages {sorted(allowed_languages)}, observed extras {unexpected}",
            dataset=name,
        )
    return ({
        "path": str(path), "sha256": sha256_file(path), "rows": row_count,
        "columns": len(schema_names), "key": key_column, "unique_keys": len(keys),
        "blank_keys": blank_keys, "duplicate_keys": duplicates,
        "key_sha256": stable_id_hash(keys), "languages": dict(sorted(languages.items())),
        "metric_status_counts": dict(sorted(status_counts.items())),
        "metric_value_counts": dict(sorted(value_counts.items())),
    }, keys, problems)


def filter_matches(value: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(value, bool) and value is expected
    if expected is None:
        return is_null(value)
    return clean(value) == clean(expected)


def authoritative_key_sources(
    context: Context, maximum_errors: int,
) -> tuple[dict[str, set[str]], dict[str, Any], Problems]:
    problems = Problems(maximum_errors)
    keys_by_source: dict[str, set[str]] = {}
    records: dict[str, Any] = {}
    configured_inputs = context.assembly_config.get("inputs", {})
    for name, spec in context.policy.get("authoritative_key_sources", {}).items():
        input_name = clean(spec.get("assembly_input"))
        input_spec = configured_inputs.get(input_name)
        if not isinstance(input_spec, Mapping):
            problems.add(
                "key_source_input_missing",
                f"authoritative key source {name!r} refers to absent assembly input {input_name!r}",
            )
            continue
        path = resolve(context.root, input_spec["path"])
        key_column = clean(spec.get("key"))
        filter_column = clean(spec.get("filter_column"))
        columns = [key_column, *([filter_column] if filter_column else [])]
        parquet = pq.ParquetFile(path)
        missing = sorted(set(columns) - set(parquet.schema_arrow.names))
        if missing:
            problems.add(
                "key_source_schema_missing",
                f"authoritative key source {name!r} lacks columns {missing}", path=str(path),
            )
            continue
        values: set[str] = set()
        duplicate_count = 0
        blank_count = 0
        selected_rows = 0
        for batch in parquet.iter_batches(columns=columns, batch_size=8192):
            for row in batch.to_pylist():
                if filter_column and not filter_matches(row.get(filter_column), spec.get("filter_value")):
                    continue
                selected_rows += 1
                key = clean(row.get(key_column))
                if not key:
                    blank_count += 1
                elif key in values:
                    duplicate_count += 1
                else:
                    values.add(key)
        if blank_count or duplicate_count or selected_rows != len(values):
            problems.add(
                "key_source_not_unique",
                f"{name}: selected={selected_rows}, unique={len(values)}, "
                f"blank={blank_count}, duplicate={duplicate_count}",
                path=str(path),
            )
        keys_by_source[str(name)] = values
        records[str(name)] = {
            "assembly_input": input_name, "path": str(path), "sha256": sha256_file(path),
            "key": key_column, "filter_column": filter_column or None,
            "filter_value": spec.get("filter_value") if filter_column else None,
            "selected_rows": selected_rows, "unique_keys": len(values),
            "blank_keys": blank_count, "duplicate_keys": duplicate_count,
            "key_sha256": stable_id_hash(values),
        }
    return keys_by_source, records, problems


def relational_key_checks(
    key_sets: Mapping[str, set[str]], authoritative: Mapping[str, set[str]],
    dataset_specs: Mapping[str, Mapping[str, Any]], problems: Problems,
) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    def equal(left: str, right: str, code: str) -> None:
        if left not in key_sets or right not in key_sets:
            return
        missing = key_sets[left] - key_sets[right]
        extra = key_sets[right] - key_sets[left]
        passed = not missing and not extra
        checks[code] = {"passed": passed, "missing": len(missing), "extra": len(extra)}
        if not passed:
            problems.add(
                "relational_key_drift",
                f"{left}/{right}: missing={len(missing)}, extra={len(extra)}",
            )

    def subset(child: str, parent: str, code: str) -> None:
        if child not in key_sets or parent not in key_sets:
            return
        extra = key_sets[child] - key_sets[parent]
        passed = not extra
        checks[code] = {"passed": passed, "extra": len(extra)}
        if not passed:
            problems.add(
                "relational_key_drift", f"{child} has {len(extra)} keys outside {parent}",
            )

    equal("row_preserving", "repair_by_row", "row_and_repair_keys_equal")
    subset("clean_unified", "observation_deduplicated", "clean_subset_observations")
    subset("clean_c_cpp", "clean_unified", "c_cpp_subset_clean")
    subset("clean_java", "clean_unified", "java_subset_clean")
    subset("clean_python", "clean_unified", "python_subset_clean")
    subset("repair_clean_pairs", "observation_deduplicated", "repair_subset_observations")
    if all(name in key_sets for name in ("clean_c_cpp", "clean_java", "clean_python", "clean_unified")):
        views = [key_sets["clean_c_cpp"], key_sets["clean_java"], key_sets["clean_python"]]
        overlap = sum(len(views[i] & views[j]) for i in range(3) for j in range(i + 1, 3))
        union = set().union(*views)
        passed = overlap == 0 and union == key_sets["clean_unified"]
        checks["language_views_partition_clean"] = {
            "passed": passed, "overlap": overlap,
            "missing": len(key_sets["clean_unified"] - union),
            "extra": len(union - key_sets["clean_unified"]),
        }
        if not passed:
            problems.add("relational_key_drift", "language views do not partition clean_unified")
    for dataset, spec in dataset_specs.items():
        source = clean(spec.get("expected_key_source"))
        if not source:
            continue
        if dataset not in key_sets or source not in authoritative:
            problems.add(
                "authoritative_key_comparison_missing",
                f"cannot compare dataset {dataset!r} with key source {source!r}",
            )
            continue
        missing = authoritative[source] - key_sets[dataset]
        extra = key_sets[dataset] - authoritative[source]
        passed = not missing and not extra
        checks[f"{dataset}_equals_{source}"] = {
            "passed": passed, "missing": len(missing), "extra": len(extra),
            "expected_key_sha256": stable_id_hash(authoritative[source]),
            "observed_key_sha256": stable_id_hash(key_sets[dataset]),
        }
        if not passed:
            problems.add(
                "authoritative_key_drift",
                f"{dataset}/{source}: missing={len(missing)}, extra={len(extra)}",
            )
    return checks


def merge_problems(target: Problems, source: Problems) -> None:
    target.total += source.total
    target.counts.update(source.counts)
    remaining = max(0, target.maximum - len(target.retained))
    target.retained.extend(source.retained[:remaining])


def validate(policy_path: Path, *, maximum_errors: int | None = None) -> dict[str, Any]:
    context = load_context(policy_path)
    maximum = maximum_errors or int(context.policy["reports"]["maximum_retained_errors"])
    gate = preflight(policy_path, maximum_errors=maximum)
    if gate.get("ready_to_validate") is not True:
        return {
            "schema_version": 1, "validator_id": VALIDATOR_ID,
            "validator_version": VALIDATOR_VERSION, "stage": "final_dataset_validation",
            "created_at_utc": utcnow(), "complete": False, "valid": False,
            "validation_started": False, "blocked_reason": "preflight_not_ready",
            "preflight": gate, "datasets": {}, "error_count": gate.get("error_count", 1),
            "errors": gate.get("errors", []), "understand_used": False,
            "released_numeric_metrics_read": False,
        }
    problems = Problems(maximum)
    metric_names, metric_defs = metric_inventory(context.union)
    feature_audit = validate_feature_allowlists(context, metric_names, metric_defs, problems)
    authoritative_keys, authoritative_records, key_problems = authoritative_key_sources(
        context, maximum
    )
    merge_problems(problems, key_problems)
    _repair_bases, repair_names = repair_columns(context.union)
    metric_policy = ValueStatusPolicy.from_mapping(context.policy["status_value_policy"])
    repair_policy = ValueStatusPolicy.from_mapping(context.policy["repair_status_value_policy"])
    non_python_status = clean(
        context.policy["status_value_policy"]["python_only_non_python_status"]
    )
    assembly = load_json(context.assembly_manifest_path)
    datasets: dict[str, Any] = {}
    key_sets: dict[str, set[str]] = {}
    for name, spec in context.policy.get("datasets", {}).items():
        output_key = clean(spec["output_key"])
        path = expected_output_path(context, output_key)
        record, keys, local = validate_dataset(
            str(name), spec, path, metric_names=metric_names, metric_defs=metric_defs,
            repair_names=repair_names, metric_policy=metric_policy,
            repair_policy=repair_policy, non_python_status=non_python_status,
            maximum_errors=maximum,
        )
        descriptor = assembly["outputs"][output_key]
        if record.get("rows") != int(descriptor.get("rows", -1)):
            local.add(
                "dataset_manifest_row_count_mismatch",
                f"observed {record.get('rows')}, manifest {descriptor.get('rows')}",
                dataset=str(name), path=str(path),
            )
        expected_from = clean(spec.get("expected_rows_from"))
        if expected_from:
            expected = int(context.assembly_config["population_snapshot"][expected_from])
            if record.get("rows") != expected:
                local.add(
                    "dataset_expected_row_count_mismatch",
                    f"observed {record.get('rows')}, expected {expected}",
                    dataset=str(name), path=str(path),
                )
        datasets[str(name)] = {**record, **local.summary()}
        key_sets[str(name)] = keys
        merge_problems(problems, local)
    relational = relational_key_checks(
        key_sets, authoritative_keys, context.policy.get("datasets", {}), problems
    )
    valid = problems.total == 0
    return {
        "schema_version": 1, "validator_id": VALIDATOR_ID,
        "validator_version": VALIDATOR_VERSION, "stage": "final_dataset_validation",
        "created_at_utc": utcnow(), "complete": valid, "valid": valid,
        "validation_started": True, "blocked_reason": "" if valid else "invariants_failed",
        "policy": {"path": str(context.policy_path), "sha256": sha256_file(context.policy_path)},
        "assembly_manifest": {
            "path": str(context.assembly_manifest_path),
            "sha256": sha256_file(context.assembly_manifest_path),
        },
        "contracts": {
            "assembly_configuration_sha256": sha256_file(context.assembly_config_path),
            "metric_union_sha256": sha256_file(context.union_path),
            "metric_pipeline_sha256": sha256_file(context.pipeline_path),
            "analysis_protocol_sha256": sha256_file(context.analysis_path),
        },
        "metric_count": len(metric_names), "repair_metric_cell_count": len(repair_names),
        "feature_allowlist_audit": feature_audit,
        "authoritative_key_sources": authoritative_records,
        "datasets": datasets, "relational_key_checks": relational,
        "invariants": {
            "manifest_hash_chain_current": gate["ready_to_validate"],
            "reviewed_custom_source_provenance_verified": True,
            "end_to_end_custom_metric_provenance_verified": True,
            "metric_status_maps_exact": valid,
            "ok_status_never_null": valid,
            "failure_status_never_numeric_unless_explicit_partial": valid,
            "pending_retryable_internal_statuses_absent": valid,
            "python_only_values_absent_from_non_python_rows": valid,
            "dataset_keys_and_relations_exact": valid,
            "predictor_feature_allowlists_leakage_safe": valid,
            "released_numeric_metrics_read": False,
            "understand_used": False,
        },
        **problems.summary(),
    }


def report_paths(
    context: Context, command: str, report: Path | None, manifest: Path | None,
) -> tuple[Path, Path]:
    reports = context.policy["reports"]
    if command == "preflight":
        default_report, default_manifest = reports["preflight"], reports["preflight_manifest"]
    else:
        default_report, default_manifest = reports["validation"], reports["validation_manifest"]
    return (
        report.resolve() if report else resolve(context.root, default_report),
        manifest.resolve() if manifest else resolve(context.root, default_manifest),
    )


def write_bundle(
    report: Mapping[str, Any], report_path: Path, manifest_path: Path,
    context: Context, command: str,
) -> None:
    atomic_json(report_path, report)
    manifest = {
        "schema_version": 1, "stage": (
            "final_dataset_validation_preflight_manifest"
            if command == "preflight" else "09_final_dataset_validation"
        ),
        "created_at_utc": utcnow(), "complete": bool(
            report.get("ready_to_validate") if command == "preflight" else report.get("valid")
        ),
        "generated_by": str(SCRIPT), "generated_by_sha256": sha256_file(SCRIPT),
        "policy": {"path": str(context.policy_path), "sha256": sha256_file(context.policy_path)},
        "assembly_manifest": {
            "path": str(context.assembly_manifest_path),
            "sha256": (
                sha256_file(context.assembly_manifest_path)
                if context.assembly_manifest_path.is_file() else None
            ),
        },
        "report": {"path": str(report_path), "sha256": sha256_file(report_path)},
        "invariants": {
            "upstream_files_modified": False, "final_datasets_modified": False,
            "extractors_launched": False, "released_numeric_metrics_read": False,
            "understand_used": False,
            "reviewed_custom_source_provenance_verified": bool(
                report.get("invariants", {}).get(
                    "reviewed_custom_source_provenance_verified"
                )
            ),
            "end_to_end_custom_metric_provenance_verified": bool(
                report.get("invariants", {}).get(
                    "end_to_end_custom_metric_provenance_verified"
                )
            ),
        },
    }
    atomic_json(manifest_path, manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "validate"):
        child = subparsers.add_parser(name)
        child.add_argument("--config", type=Path, default=DEFAULT_POLICY)
        child.add_argument("--report", type=Path)
        child.add_argument("--manifest", type=Path)
        child.add_argument("--max-errors", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_errors is not None and args.max_errors < 1:
        raise SystemExit("--max-errors must be positive")
    context = load_context(args.config)
    report_path, manifest_path = report_paths(
        context, args.command, args.report, args.manifest
    )
    if args.command == "preflight":
        report = preflight(args.config, maximum_errors=args.max_errors)
        write_bundle(report, report_path, manifest_path, context, args.command)
        print(json.dumps({
            "ready_to_validate": report["ready_to_validate"],
            "datasets_opened": report["datasets_opened"],
            "errors": report["error_count"], "report": str(report_path),
            "manifest": str(manifest_path),
        }, sort_keys=True))
        return 0 if report["ready_to_validate"] else 2
    report = validate(args.config, maximum_errors=args.max_errors)
    write_bundle(report, report_path, manifest_path, context, args.command)
    print(json.dumps({
        "valid": report["valid"], "validation_started": report["validation_started"],
        "errors": report["error_count"], "report": str(report_path),
        "manifest": str(manifest_path),
    }, sort_keys=True))
    if not report["validation_started"]:
        return 2
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
