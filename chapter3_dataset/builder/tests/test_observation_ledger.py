from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import build_observation_ledger as observations  # noqa: E402


def test_observation_id_is_deterministic_and_field_delimited() -> None:
    first = observations.make_observation_id(["ab", "c", "", "d"])
    again = observations.make_observation_id(["ab", "c", "", "d"])
    differently_partitioned = observations.make_observation_id(["a", "bc", "", "d"])
    assert first == again
    assert first != differently_partitioned
    assert len(first) == 24
