"""Every code robolint can report has a kind of problem, a help text and a place in the README."""

import re
from pathlib import Path

from robolint.findings import PROBLEMS
from robolint.report import HELP

ROOT = Path(__file__).resolve().parents[1]
SRC = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "src" / "robolint").rglob("*.py"))
CODES = set(re.findall(r'(?:Finding\(|\(|yield \()\s*"([A-Z]+_[A-Z_]+)",\s*(?:[EWI],|f?"|I if)', SRC))


def test_codes_are_explained():
    assert len(CODES) > 60
    assert not [c for c in CODES if c not in PROBLEMS], "no kind of problem"
    assert not [c for c in CODES if c not in HELP], "no help text"


def test_the_readme_lists_every_kind_of_problem():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not [k for k in set(PROBLEMS.values()) if f"`{k}`" not in readme]
    quiet = {"advice", "note", "video"}
    assert not [c for c, k in PROBLEMS.items() if k not in quiet and c in CODES and f"`{c}`" not in readme]
