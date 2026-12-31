"""A team's settings in one file, `robolint.toml`, so everyone and every computer checks the same way.

    robot = "fr3"                    # a known arm, a JSON file or a URDF (paths count from this file)
    videos = true
    fail_under = 85
    fail_on_error = true
    action_keys = ["action.left_arm", "action.right_arm"]
    state_keys = ["observation.state"]
    grippers = ["gripper.pos"]

    [weights]
    IDLE_PADDING = 0.0

    [[accept]]                       # a finding the team has looked at and lives with
    code = "JOINT_DEAD"
    episodes = [3, 7]                # leave out to accept it everywhere
    reason = "wrist lock is on in these takes"

What is given on the command line wins over the file.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dataset import DatasetError
from .findings import PROBLEMS, Finding

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

FILE = "robolint.toml"
KEYS = {
    "robot": str,
    "videos": bool,
    "fail_under": (int, float),
    "fail_on_error": bool,
    "action_keys": list,
    "state_keys": list,
    "grippers": list,
    "state_grippers": list,
    "weights": dict,
    "accept": list,
}


@dataclass(frozen=True)
class Accept:
    code: str
    reason: str
    episodes: frozenset[int] | None = None  # None: everywhere

    def covers(self, f: Finding) -> bool:
        return f.code == self.code and (self.episodes is None or f.episode in self.episodes)


@dataclass
class Settings:
    path: Path | None = None
    values: dict[str, Any] = field(default_factory=dict)
    accept: tuple[Accept, ...] = ()

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


def _accept(row: Any, where: str) -> Accept:
    if not isinstance(row, dict) or set(row) - {"code", "reason", "episodes"}:
        raise DatasetError(f"{where}: every [[accept]] has a code, a reason and, if you like, episodes")
    code, reason, eps = row.get("code"), row.get("reason"), row.get("episodes")
    if code not in PROBLEMS:
        raise DatasetError(f"{where}: [[accept]] has an unknown code {code!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise DatasetError(f"{where}: [[accept]] of {code} needs a reason, so the next person knows why")
    if eps is not None and not (
        isinstance(eps, list) and eps and all(isinstance(e, int) and not isinstance(e, bool) for e in eps)
    ):
        raise DatasetError(f"{where}: episodes of {code} must be a list of episode numbers")
    return Accept(code, reason.strip(), None if eps is None else frozenset(eps))


def load(path: str | Path | None = None) -> Settings:
    """Read a settings file. Without a path, robolint.toml in the current folder, if there is one. A file inside a
    dataset is never read by itself: data you downloaded must not decide how it is checked."""
    p = Path(path).expanduser() if path else Path.cwd() / FILE
    if not p.is_file():
        if path:
            raise DatasetError(f"settings file {path} does not exist")
        return Settings()
    try:
        d = tomllib.loads(p.read_text(encoding="utf-8-sig"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise DatasetError(f"{p.name} is not valid TOML: {e}") from e
    for k, v in d.items():
        if k not in KEYS:
            raise DatasetError(f"{p.name}: unknown setting {k!r} (known: {', '.join(sorted(KEYS))})")
        kind = KEYS[k]
        if not isinstance(v, kind) or (isinstance(v, bool) and kind is not bool):
            raise DatasetError(f"{p.name}: {k} has the wrong kind of value: {v!r}")
    accept = tuple(_accept(r, p.name) for r in d.pop("accept", []))
    if "robot" in d and (p.parent / d["robot"]).is_file():
        d["robot"] = str(p.parent / d["robot"])
    return Settings(path=p, values=d, accept=accept)
