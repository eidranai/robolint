"""What changed since an earlier report, so a check can stop on new problems and leave known ones alone."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .dataset import DatasetError
from .findings import Finding, Severity

if TYPE_CHECKING:
    from .api import Result

LEVEL = {s.label: s for s in Severity}


@dataclass
class Change:
    new: list[Finding] = field(default_factory=list)  # warnings and errors that were not there, or were milder
    gone: list[tuple[int | None, str]] = field(default_factory=list)
    score_before: float | None = None

    def new_errors(self) -> list[Finding]:
        return [f for f in self.new if f.weighs >= Severity.ERROR]


def since(result: Result, earlier: str | Path) -> Change:
    """Compare with a report written by `--json`. Episodes are told apart by number, so new recordings must be added
    at the end; after episodes were removed or renumbered, write a new report to compare with."""
    try:
        d = json.loads(Path(earlier).expanduser().read_text(encoding="utf-8"))
        old: dict[tuple[int | None, str], int] = {}
        for f in d["findings"]:
            k = (f.get("episode"), f["code"])
            old[k] = max(old.get(k, 0), int(LEVEL[f["severity"]]), int(LEVEL.get(f.get("scored_as"), 0)))
        before = d.get("score")
    except OSError as e:
        raise DatasetError(f"could not read the earlier report {earlier}: {e.strerror or e}") from e
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise DatasetError(f"{earlier} is not a robolint JSON report") from e
    c = Change(score_before=before if isinstance(before, (int, float)) else None)
    now = {(f.episode, f.code) for f in result.findings}
    seen = set()
    for f in sorted(result.findings, key=lambda f: -int(f.weighs)):
        k = (f.episode, f.code)
        if f.weighs >= Severity.WARNING and k not in seen and int(f.weighs) > old.get(k, 0):
            c.new.append(f)
        seen.add(k)
    c.gone = sorted(
        (k for k, s in old.items() if s >= Severity.WARNING and k not in now),
        key=lambda k: (-1 if k[0] is None else k[0], k[1]),
    )
    return c
