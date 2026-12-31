"""Check every recording the moment it is saved, while the robot is still set up and it can simply be done again."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import ros2
from .api import lint
from .checks import Config
from .dataset import DatasetError
from .findings import Finding, Severity


@dataclass
class Take:
    """The verdict on one new recording."""

    name: str
    problems: list[Finding] = field(default_factory=list)
    unreadable: str | None = None
    again: bool = False  # an earlier recording that looks worse now that there are others to compare it with

    @property
    def verdict(self) -> str:
        if self.unreadable or any(f.weighs >= Severity.ERROR for f in self.problems):
            return "RECORD AGAIN"
        return "LOOK" if self.problems else "KEEP"

    def to_dict(self) -> dict[str, Any]:
        return {
            "recording": self.name,
            "verdict": self.verdict,
            "problems": [{"code": f.code, "level": f.weighs.label, "message": f.message} for f in self.problems],
            **({"unreadable": self.unreadable} if self.unreadable else {}),
        }

    def line(self) -> str:
        why = self.unreadable or "; ".join(dict.fromkeys(f.message for f in self.problems[:3]))
        name = self.name + (" (earlier)" if self.again else "")
        return f"{self.verdict:<13} {name}" + (f"  {why}" if why else "")


MCAP_END = b"\x89MCAP0\r\n"
CONTEXT = 12  # how many recordings a new one is compared with
ORDER = {"KEEP": 0, "LOOK": 1, "RECORD AGAIN": 2}
PATIENCE = 30.0  # seconds without a change after which an unfinished file is called broken


def _closed(f: Path) -> bool:
    """A finished MCAP file ends with the format's own mark; one still being recorded does not."""
    try:
        with f.open("rb") as h:
            h.seek(-len(MCAP_END), 2)
            return h.read() == MCAP_END
    except OSError:
        return False


def _link(src: Path, dst: Path) -> None:
    try:
        os.symlink(src.resolve(), dst)
    except OSError:  # Windows without the right to make links
        shutil.copyfile(src, dst)


def _stamp(files: list[Path]) -> tuple:
    out = []
    for f in files:
        try:
            s = f.stat()
        except OSError:
            continue  # being replaced right now
        out.append((str(f), s.st_size, s.st_mtime_ns))
    return tuple(out)


class Watcher:
    """Call `look()` every second or so; it yields a Take for each recording that is new and finished.

    A folder of ROS 2 bags is judged bag by bag. A LeRobot dataset is read again whenever its files change and its new
    episodes are judged against all the others. A recording counts as finished once its files have stayed the same
    between two looks and can be opened.
    """

    def __init__(
        self,
        folder: str | Path,
        config: Config | None = None,
        *,
        include_old: bool = False,
        patience: float = PATIENCE,
        **lint_args,
    ):
        self.folder = Path(folder).expanduser()
        if not self.folder.is_dir():
            raise DatasetError(f"{folder} is not a folder")
        self.config = config or Config()
        self.topics = {k: lint_args.pop(k, None) for k in ("state_topic", "action_topic")}
        self.lint_args = lint_args
        self.recent: list[ros2.Bag] = []
        self.said: dict[str, str] = {}
        self.patience = patience
        self.done: set[tuple] = set()  # bags already judged, as they were then
        self.judged: set[int] = set()  # episodes of a LeRobot dataset
        self.before: dict[str, tuple[tuple, float]] = {}  # what changed last, and when
        self.stale: tuple | None = None
        if not include_old:
            self._skip_what_is_there()

    @property
    def is_lerobot(self) -> bool:
        return (self.folder / "meta" / "info.json").is_file()

    def _files(self) -> list[Path]:
        return sorted(p for d in ("meta", "data") for p in (self.folder / d).rglob("*") if p.is_file())

    def _skip_what_is_there(self) -> None:
        if self.is_lerobot:
            try:
                self.judged = {
                    e.index for e in lint(self.folder, config=self.config, **self.lint_args).dataset.episodes
                }
                self.stale = _stamp(self._files())
            except DatasetError:
                pass
        else:
            bags = [b for b in ros2.find_bags(self.folder) if all(_closed(f) for f in b.files)]
            self.done = {_stamp(b.files) for b in bags}
            self.recent = bags[-CONTEXT:]

    def look(self) -> Iterator[Take]:
        yield from self._lerobot() if self.is_lerobot else self._bags()

    def _quiet(self, name: str, now: tuple) -> float | None:
        """Seconds since these files last changed, or None if they changed since the last look."""
        was = self.before.get(name)
        if was is None or was[0] != now:
            self.before[name] = (now, time.monotonic())
            return None
        return time.monotonic() - was[1]

    def _bags(self) -> Iterator[Take]:
        for bag in ros2.find_bags(self.folder):
            now = _stamp(bag.files)
            if not now or now in self.done:
                continue
            quiet = self._quiet(bag.name, now)
            if quiet is None:
                continue  # still being written, or seen for the first time
            if not all(_closed(f) for f in bag.files):
                if quiet >= self.patience:
                    self.done.add(now)
                    yield Take(bag.name, unreadable="the file was never finished (was the recorder stopped cleanly?)")
                continue
            self.done.add(now)
            yield from self._judge(bag)

    def _judge(self, bag: ros2.Bag) -> Iterator[Take]:
        """Judge a bag next to the last ones: that a robot stood still, or moved the wrong way, only shows against
        recordings where it did not. An earlier one is told again if it now looks worse than it did."""
        group = [*self.recent, bag]
        with tempfile.TemporaryDirectory(prefix="robolint-") as tmp:
            names = {}
            for i, b in enumerate(group):
                where = Path(tmp) / "in" / f"{i:04d}"
                where.mkdir(parents=True)
                (where / "metadata.yaml").touch()  # one bag, however many files it was split into
                for f in b.files:
                    _link(f, where / f.name)
                names[f"{i:04d}"] = b.name
            try:
                conv = ros2.convert(
                    Path(tmp) / "in",
                    Path(tmp) / "out",
                    state_topic=self.topics.get("state_topic"),
                    action_topic=self.topics.get("action_topic"),
                )
                lost = [
                    m for _, m, d in conv.problems if d.get("file") in (group[-1].name, *(f.name for f in bag.files))
                ]
                if conv.empty or lost:
                    yield Take(bag.name, unreadable=lost[0] if lost else "nothing in it could be read")
                    return
                r = lint(conv.root, config=self.config, **self.lint_args)
            except DatasetError as e:
                yield Take(bag.name, unreadable=str(e).replace(str(Path(tmp) / "in"), str(self.folder)))
                return
            of = {int(e): names[s] for e, s in (r.episode_sources(True)).items() if s in names}
            found = {ep: _worst_first(r.episode_findings(ep)) for ep in of}
        if len(group) == 1:
            found = {ep: _worst_first(r.findings) for ep in of}
        for ep, name in of.items():
            take = Take(name, found[ep], again=name != bag.name)
            if not take.again or ORDER[take.verdict] > ORDER[self.said.get(name, "KEEP")]:
                self.said[name] = take.verdict
                yield take
        if self.said.get(bag.name) != "RECORD AGAIN":
            self.recent = group[-CONTEXT:]

    def _lerobot(self) -> Iterator[Take]:
        now = _stamp(self._files())
        if now == self.stale:
            return
        if self._quiet("", now) is None:
            return
        try:
            r = lint(self.folder, config=self.config, **self.lint_args)
        except DatasetError:
            return  # half written: LeRobot closes its files at the end of an episode or of the session
        self.stale = now
        for ep in r.dataset.episodes:
            name = f"episode {ep.index}"
            take = Take(name, _worst_first(r.episode_findings(ep.index)), again=ep.index in self.judged)
            if not take.again or (name in self.said and ORDER[take.verdict] > ORDER[self.said[name]]):
                self.judged.add(ep.index)
                self.said[name] = take.verdict
                yield take


def _worst_first(found: list[Finding]) -> list[Finding]:
    return sorted((f for f in found if f.weighs >= Severity.WARNING), key=lambda f: -int(f.weighs))


def run(
    w: Watcher,
    *,
    every: float = 1.0,
    log: Path | None = None,
    bell: bool = True,
    say: Callable[[str], None] = print,
    looks: int | None = None,
) -> dict[str, int]:
    """Look until stopped with Ctrl+C (or `looks` times). Returns how many recordings got each verdict."""
    count = {"KEEP": 0, "LOOK": 0, "RECORD AGAIN": 0}
    n = 0
    try:
        while looks is None or n < looks:
            n += 1
            for take in w.look():
                count[take.verdict] += 1
                say(take.line() + ("\a" if bell and take.verdict == "RECORD AGAIN" else ""))
                if log:
                    with log.open("a", encoding="utf-8") as h:
                        h.write(json.dumps({"time": time.time(), **take.to_dict()}) + "\n")
            if looks is None or n < looks:
                time.sleep(every)
    except KeyboardInterrupt:
        pass
    return count
