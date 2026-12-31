"""Reports for build servers: JUnit XML, which nearly all of them read, and notes and a summary on GitHub."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

from .findings import Severity

if TYPE_CHECKING:
    from .api import Result
    from .compare import Change


def _clean(s: str) -> str:
    return re.sub(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "?", s)


def write_junit(r: Result, path: Path) -> None:
    """One test per episode, and one for the dataset as a whole. Errors fail a test; warnings are printed with it."""
    rows: list[tuple[str, list]] = [("dataset", r.dataset_findings)]
    rows += [(f"episode {ep.index}", r.episode_findings(ep.index)) for ep in r.dataset.episodes]
    suite = ET.Element("testsuite", name=_clean(f"robolint {r.source}"), tests=str(len(rows)), time=f"{r.seconds:.2f}")
    failed = 0
    for name, found in rows:
        case = ET.SubElement(suite, "testcase", classname="robolint", name=name)
        bad = [f for f in found if f.weighs >= Severity.ERROR]
        if bad:
            failed += 1
            msg = ", ".join(dict.fromkeys(f.code for f in bad))
            ET.SubElement(case, "failure", message=msg).text = _clean("\n".join(f"{f.code}: {f.message}" for f in bad))
        rest = [f for f in found if f.weighs == Severity.WARNING]
        if rest:
            ET.SubElement(case, "system-out").text = _clean("\n".join(f"warning {f.code}: {f.message}" for f in rest))
    suite.set("failures", str(failed))
    root = ET.Element("testsuites")
    root.append(suite)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _note(s: str) -> str:
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _cell(s: str) -> str:
    s = _clean(s).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
    return re.sub(r"([<>\[\]`*_@])", r"\\\1", s)


def github_notes(r: Result, change: Change | None = None, most: int = 10) -> list[str]:
    """Lines GitHub shows on the run. With an earlier report, only what is new."""
    found = change.new if change else [f for f in r.findings if f.weighs >= Severity.WARNING]
    found = sorted(found, key=lambda f: -int(f.weighs))
    out = []
    for f in found[:most]:
        kind = "error" if f.weighs >= Severity.ERROR else "warning"
        at = "dataset" if f.episode is None else f"episode {f.episode}"
        out.append(f"::{kind} title=robolint {f.code}::{_note(_clean(f'{at}: {f.message}'))}")
    if len(found) > most:
        out.append(f"::notice title=robolint::{len(found) - most} more in the report")
    return out


def github_summary(r: Result, change: Change | None = None) -> str:
    s = r.scores
    out = [
        f"### robolint: {s.dataset_score:.1f}/100, grade {s.grade}",
        "",
        f"`{r.source.replace('`', '')}`: {len(r.dataset.episodes)} episodes, {s.episodes_with_errors} with errors, "
        f"{s.episodes_with_warnings} with warnings.",
        "",
    ]
    if change is not None:
        was = "" if change.score_before is None else f" The score was {change.score_before:.1f}."
        out += [f"Since the last report: {len(change.new)} new, {len(change.gone)} gone.{was}", ""]
    rows = change.new if change else [f for f in r.findings if f.weighs >= Severity.WARNING]
    if rows:
        out += ["| Where | Level | Problem | What |", "|---|---|---|---|"]
        for f in sorted(rows, key=lambda f: -int(f.weighs))[:25]:
            at = "dataset" if f.episode is None else f"episode {f.episode}"
            out.append(f"| {at} | {f.weighs.label} | {f.code} | {_cell(f.message)} |")
        if len(rows) > 25:
            out.append(f"\n{len(rows) - 25} more in the report.")
    return "\n".join(out) + "\n"


def to_github(r: Result, change: Change | None = None) -> None:
    for line in github_notes(r, change):
        print(line)
    if f := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(f, "a", encoding="utf-8") as h:
            h.write(github_summary(r, change))
