#!/usr/bin/env python3
"""Represent out-of-int64 exact integers when writing derived Parquet views.

`config/paper_metric_union.yaml` requires NPATH to "use arbitrary precision and
record overflow rather than silently cap", so `product_countpath` and
`file_countpath` legitimately exceed int64 (observed up to 110 decimal digits).
Parquet has no integer type that wide -- even `decimal256` stops at 76 digits --
so a derived Parquet view cannot carry the exact integer.

The exact arbitrary-precision values are not lost: they remain in the
authoritative JSONL extraction shards under `data/production/source_metric_outputs/`,
whose hashes are frozen by the static partition manifests. This helper converts
only the derived Parquet projection to float64, which preserves magnitude and
therefore the rank order used by every downstream statistic, and reports every
coercion so the caller records it in its manifest. No value is capped, clipped,
or replaced by zero.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def coerce_bigint_columns(frame: pd.DataFrame) -> dict[str, int]:
    """Cast columns holding out-of-int64 integers to float64, in place.

    Returns a {column: out_of_range_row_count} map for manifest provenance.
    """
    coercions: dict[str, int] = {}
    for column in frame.columns:
        if frame[column].dtype != object:
            continue
        out_of_range = int(frame[column].map(
            lambda value: _is_exact_int(value) and not (INT64_MIN <= value <= INT64_MAX)
        ).sum())
        if not out_of_range:
            continue
        coercions[column] = out_of_range
        frame[column] = frame[column].map(
            lambda value: float(value) if _is_exact_int(value) else value
        ).astype("float64")
    return coercions


def demo() -> None:
    huge = 10 ** 90
    frame = pd.DataFrame({
        "product_countpath": [1, huge, 3],
        "product_cyclomatic": [1, 2, 3],
        "language": ["python", "python", "java"],
    })
    coercions = coerce_bigint_columns(frame)
    assert coercions == {"product_countpath": 1}, coercions
    assert str(frame["product_countpath"].dtype) == "float64"
    assert frame["product_countpath"].iloc[1] == float(huge)
    assert str(frame["product_cyclomatic"].dtype) != "float64"
    assert list(frame["language"]) == ["python", "python", "java"]
    # A frame that fits int64 is left completely alone.
    small = pd.DataFrame({"file_countpath": [1, 2, INT64_MAX]})
    assert coerce_bigint_columns(small) == {}
    print("parquet_bigint demo ok")


if __name__ == "__main__":
    demo()
