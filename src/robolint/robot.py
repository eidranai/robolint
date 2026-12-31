"""What a robot can do: joint names, units and limits, read from a small JSON file or a URDF.

The JSON file is what `--robot` takes:

    {
      "fps": 30,
      "joints": [
        {"name": "shoulder_pan.pos", "unit": "deg", "lower": -110, "upper": 110, "max_speed": 180, "max_effort": 3.0}
      ]
    }

Every field except the name is optional, and what is not given is not judged. "unit" is the unit of the
recorded values and of the limits next to it; speeds are that unit per second. A URDF works too: its limits
are in radians (or metres), and robolint works out whether the recording is in radians or degrees.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .dataset import DatasetError

MAX_BYTES = 20_000_000
UNITS = {
    "rad": ("rad", "radian", "radians"),
    "deg": ("deg", "degree", "degrees", "°"),
    "m": ("m", "meter", "meters", "metre", "metres"),
    "mm": ("mm", "millimeter", "millimeters", "millimetre", "millimetres"),
    "percent": ("percent", "%", "normalized", "norm"),
}
FIELDS = {
    "lower": ("lower", "min", "min_position", "position_min", "lower_limit"),
    "upper": ("upper", "max", "max_position", "position_max", "upper_limit"),
    "max_speed": ("max_speed", "max_velocity", "velocity", "velocity_limit", "speed", "speed_limit"),
    "max_effort": (
        "max_effort",
        "max_torque",
        "effort",
        "torque",
        "effort_limit",
        "torque_limit",
        "force",
        "max_force",
    ),
}


@dataclass(frozen=True)
class Joint:
    name: str
    unit: str | None = None  # "rad", "deg", "m", "mm", "percent", or None when not given
    lower: float | None = None
    upper: float | None = None
    max_speed: float | None = None  # unit per second
    max_effort: float | None = None  # in the unit of the recorded effort

    @property
    def is_angle(self) -> bool:
        return self.unit in ("rad", "deg")

    def scaled(self, k: float, unit: str) -> Joint:
        """The same joint with its limits in another unit (`k` new units per old one)."""
        s = {f: None if getattr(self, f) is None else getattr(self, f) * k for f in ("lower", "upper", "max_speed")}
        return replace(self, unit=unit, **s)


@dataclass(frozen=True)
class Robot:
    joints: tuple[Joint, ...] = ()
    fps: float | None = None
    source: str = ""
    unit_known: bool = True  # False: the limits' unit is known but the recording's is not (URDF)
    problems: tuple[str, ...] = field(default=())
    arm: bool = False  # one of the arms robolint knows: joints count from the base, and a hand may follow them

    def match(self, names: list[str], width: int) -> list[int | None]:
        """For each joint, the state dimension it describes: by name, or by position when no name
        matches and there are as many joints as dimensions."""
        plain = [plain_name(n) for n in names]
        out: list[int | None] = []
        for j in self.joints:
            hits = [i for i, n in enumerate(names) if n == j.name]
            if len(hits) != 1:
                hits = [i for i, n in enumerate(plain) if n == plain_name(j.name)]
            out.append(hits[0] if len(hits) == 1 else None)
        if any(i is not None for i in out):
            return out
        # Recordings without names: joint_0, joint_1, ... are the dimensions, even when the state holds more
        nums = [re.fullmatch(r"joint_(\d+)", j.name.strip().lower()) for j in self.joints]
        if all(nums):
            at = [int(m[1]) for m in nums if m]
            if len(set(at)) == len(at) and max(at, default=0) < width:
                return list(at)
        if self.arm:
            return self._along_the_arm(plain, width)
        return list(range(width)) if len(self.joints) == width else out

    def _along_the_arm(self, plain: list[str], width: int) -> list[int | None]:
        """Recordings call the same joints fr3_joint1, joint_0, J1 or nothing at all: go by the numbers in the names,
        counted from 0 or 1, and by position only when the names say nothing."""
        n, none = len(self.joints), [None] * len(self.joints)
        nums = [re.search(r"(?:^|_)(?:joint|j|q|motor|axis)_?(\d+)$", p) for p in plain]
        at = {int(m[1]): i for i, m in enumerate(nums) if m}
        if len(at) == sum(m is not None for m in nums):  # two arms would give every number twice
            for first in (1, 0):
                if all(first + k in at for k in range(n)) and (first == 0 or 0 not in at):
                    return [at[first + k] for k in range(n)]
        return list(range(n)) if not plain and width in (n, n + 1) else list(none)


def plain_name(name: str) -> str:
    """A joint name without the endings recorders add: 'main_shoulder_pan.pos' -> 'main_shoulder_pan'."""
    n = re.sub(r"[\s\-/]+", "_", name.strip().lower())
    return re.sub(r"(\.|_)(pos|position|rad|deg|q|angle)$", "", n)


def _number(v: Any, what: str) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise DatasetError(f"robot file: {what} must be a number, got {v!r}")
    return float(v)


def _unit(v: Any, what: str) -> str | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    for unit, words in UNITS.items():
        if s in words:
            return unit
    raise DatasetError(f"robot file: {what} has unknown unit {v!r} (use rad, deg, m, mm or percent)")


def _joint(row: dict[str, Any], default_unit: Any) -> Joint:
    name = row.get("name")
    if not isinstance(name, str) or not name:
        raise DatasetError("robot file: every joint needs a name")
    vals = {}
    for f, keys in FIELDS.items():
        given = [k for k in keys if k in row]
        vals[f] = _number(row[given[0]], f"{given[0]} of {name}") if given else None
    j = Joint(name=name, unit=_unit(row.get("unit", default_unit), name), **vals)
    if j.lower is not None and j.upper is not None and j.lower >= j.upper:
        raise DatasetError(f"robot file: lower limit of {name} is not below its upper limit")
    return j


def _from_json(text: str, source: str) -> Robot:
    try:
        d = json.loads(text)
    except ValueError as e:
        raise DatasetError(f"robot file {source} is not valid JSON: {e}") from e
    if not isinstance(d, dict):
        raise DatasetError(f"robot file {source} must be a JSON object with a list of joints")
    rows = d.get("joints") or []
    if isinstance(rows, dict):
        rows = [{"name": k, **v} for k, v in rows.items() if isinstance(v, dict)]
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise DatasetError(f"robot file {source}: 'joints' must be a list of objects")
    return Robot(
        joints=tuple(_joint(r, d.get("unit")) for r in rows),
        fps=_number(d.get("fps", d.get("rate_hz")), "fps"),
        source=source,
    )


def _from_urdf(text: str, source: str) -> Robot:
    if re.search(r"<!\s*(DOCTYPE|ENTITY)", text, re.I):  # a URDF needs neither; entity tricks can exhaust memory
        raise DatasetError(f"robot file {source} declares XML entities and was not read")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise DatasetError(f"robot file {source} is not valid XML: {e}") from e
    joints = []
    for j in root.iter("joint"):
        kind, name, lim = j.get("type"), j.get("name"), j.find("limit")
        if kind not in ("revolute", "prismatic", "continuous") or not name:
            continue
        val = {k: _attr(lim, k) for k in ("lower", "upper", "velocity", "effort")}
        if kind == "continuous" or (val["lower"] == val["upper"]):
            val["lower"] = val["upper"] = None
        joints.append(
            Joint(
                name=name,
                unit="m" if kind == "prismatic" else "rad",
                lower=val["lower"],
                upper=val["upper"],
                max_speed=val["velocity"] or None,  # 0 means "not given" in most URDFs
                max_effort=val["effort"] or None,
            )
        )
    if not joints:
        raise DatasetError(f"robot file {source} has no movable joints")
    return Robot(joints=tuple(joints), source=source, unit_known=False)


def _attr(el: ET.Element | None, key: str) -> float | None:
    v = None if el is None else el.get(key)
    try:
        x = None if v is None else float(v)
    except ValueError:
        return None
    return x if x is None or math.isfinite(x) else None


def load_robot(path: str | Path) -> Robot:
    """Robot facts from a JSON file (see the module text), a URDF, or the name of a known arm such as "fr3"."""
    p = Path(path).expanduser()
    if not p.is_file():
        from .arms import ARMS, known

        if arm := known(str(path)):
            return arm
        raise DatasetError(f"robot file {path} does not exist (arms known by name: {', '.join(sorted(ARMS))})")
    if p.stat().st_size > MAX_BYTES:
        raise DatasetError(f"robot file {path} is larger than {MAX_BYTES // 1_000_000} MB")
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    return _from_urdf(text, p.name) if text.lstrip().startswith("<") else _from_json(text, p.name)
