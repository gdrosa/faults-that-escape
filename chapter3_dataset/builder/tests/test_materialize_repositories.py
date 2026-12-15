from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import materialize_repositories as materializer  # noqa: E402


def test_aliases_are_explicit_and_have_clone_urls() -> None:
    aliases = materializer.load_aliases(materializer.DEFAULT_ALIASES)
    assert aliases["aimtyaem/ipython"]["canonical_slug"] == "ipython/ipython"
    assert aliases["bminor/binutils-gdb"]["clone_url"].startswith("https://")


def test_requirements_deduplicate_url_variants_by_slug() -> None:
    rows = pd.DataFrame(
        [
            {"repo_slug": "owner/repo", "repo_url": "https://github.com/Owner/Repo",
             "source_request_id": "a", "fixing_commit_sha": "1", "language": "python"},
            {"repo_slug": "owner/repo", "repo_url": "https://github.com/owner/repo.git",
             "source_request_id": "b", "fixing_commit_sha": "2", "language": "cpp"},
        ]
    )
    result = materializer.aggregate_requirements(rows)
    assert len(result) == 1
    assert result.iloc[0].requested_files == 2
    assert result.iloc[0].requested_fixing_commits == 2
    assert result.iloc[0].languages == "cpp,python"
    assert "Owner/Repo" in result.iloc[0].repo_url_variants
    assert "owner/repo.git" in result.iloc[0].repo_url_variants
