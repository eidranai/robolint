"""The recording against what the robot can do: position, speed and effort limits, units and frame rate from
the robot file (`--robot`). Nothing is judged without one: robolint does not guess a robot's limits."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from ..dataset import Dataset
from ..findings import Finding, Severity
from ..robot import Joint
from . import Config
from .signals import KEYS, _as2d, _names, _runs, _width
from .state import DEG, EFFORT_KEY, HAND, _list, aligned_columns
from .timing import clock_wobble

E, W, I = Severity.ERROR, Severity.WARNING, Severity.INFO
STATE = KEYS[1]


def check(ds: Dataset, cfg: Config) -> Iterator[Finding]:
    robot = cfg.robot
    if robot is None:
        return
    fps = ds.fps
    if robot.fps:
        yield from _rates(ds, robot.fps)
    if not robot.joints:
        return
    width = _width(ds, STATE)
    if width is None:
        yield Finding("LIMITS_NOT_CHECKED", I, "the dataset has no measured state to hold against the robot file")
        return
    names = _names(ds, STATE)
    at = robot.match(names, width)
    lost = [j.name for j, i in zip(robot.joints, at, strict=True) if i is None]
    pairs = [(j, i) for j, i in zip(robot.joints, at, strict=True) if i is not None]
    if lost and (robot.unit_known or not pairs):
        yield Finding(
            "ROBOT_FILE_MISMATCH",
            W,
            f"{len(lost)} of {len(robot.joints)} joints of the robot file are not in the recording: {_list(lost)}",
            details={"joints": lost},
        )
    if not pairs:
        return
    if not names:
        names = [f"{STATE}[{i}]" for i in range(width)]
    lows, highs, eps = _extremes(ds, width)
    if not eps:
        return
    lo, hi = lows.min(axis=0), highs.max(axis=0)
    if not robot.unit_known:
        pairs = _to_recorded_unit(pairs, lo, hi)
    if robot.arm and (out := _not_this_arm(pairs, lows, highs)):
        far = [names[i] for i in out]
        yield Finding(
            "ROBOT_MISMATCH",
            W,
            f"these do not look like the joint angles of a {robot.source}: {_list(far)} {'goes' if len(far) == 1 else 'go'} "
            "far past the arm's limits in most recordings. The columns may hold the position of the hand, or another arm. "
            "Its limits were not judged",
            details={"joints": far},
        )
        return
    bare = [names[i] for j, i in pairs if j.lower is None and j.upper is None and j.max_speed is None]
    rest = sorted(set(range(width)) - {i for _, i in pairs})
    if bare or rest:
        missing = bare + [names[i] for i in rest]
        yield Finding(
            "LIMITS_NOT_CHECKED",
            I,
            f"the robot file gives no limits for {_list(missing)}: not judged",
            details={"dims": missing},
        )

    wrong = _wrong_unit(pairs, lo, hi)
    if wrong:
        yield Finding("UNIT_MISMATCH", E, wrong[0], details={"ratio": round(wrong[1], 6)})
    else:
        for pos in eps:
            yield from _positions(ds, pos, pairs, names, fps or 30.0)
            yield from _speeds(ds, pos, pairs, names, fps)
    yield from _efforts(ds, eps, pairs, names)


def _not_this_arm(pairs: list[tuple[Joint, int]], lo: np.ndarray, hi: np.ndarray) -> list[int]:
    """The dimensions that go far past the limits of an arm robolint knows by name, when that happens in most
    recordings. An arm cannot do that, so the columns hold something else."""
    if len(lo) < 2:
        return []
    out, any_far = [], np.zeros(len(lo), bool)
    for j, i in pairs:
        if j.lower is None or j.upper is None:
            continue
        room = 0.05 * (j.upper - j.lower)
        with np.errstate(invalid="ignore"):
            far = (hi[:, i] > j.upper + room) | (lo[:, i] < j.lower - room)
        any_far |= far
        if far.mean() >= 0.5:
            out.append(i)
    return out if any_far.mean() >= 0.8 else []


def _rates(ds: Dataset, want: float) -> Iterator[Finding]:
    """The declared frame rate, and the rate each recording really runs at, against the robot file."""
    fps = ds.fps
    measured = ds.info.get("source_format") == "ros2" or (fps is not None and fps != round(fps))
    if fps and abs(fps / want - 1.0) > (0.02 if measured else 0.002):
        yield Finding(
            "FPS_MISMATCH",
            E,
            f"the robot file says {want:g} frames per second, the dataset {fps:.6g}",
            details={"robot": want, "dataset": fps},
        )
        return
    off, judged = [], 0
    for ep in ds.episodes:
        ts = ep.frames.get("timestamp")
        if ts is None or ep.length < 10 or not np.all(np.isfinite(ts)):
            continue
        dt = np.diff(ts.astype(np.float64))
        usual = float(np.median(dt))
        if usual <= 0:
            continue
        judged += 1
        # Lost rows and single jumps of the clock are other findings: only the steps between them count here.
        dt = dt[(dt > 0) & (dt < 1.5 * usual)]
        wobble = float(np.std(dt)) / usual
        rate = 1.0 / float(np.mean(dt))
        # Stamps written by a program are even, and any difference shows. A real clock wobbles a little.
        if abs(rate / want - 1.0) > (0.003 if wobble < 0.01 else max(0.02, clock_wobble(dt))):
            off.append((ep.index, rate))
    if off and len(off) == judged:
        rate = float(np.median([r for _, r in off]))
        yield Finding(
            "FPS_MISMATCH",
            E,
            f"the robot file says {want:g} frames per second, but by their timestamps the recordings run at {rate:.4g}",
            details={"robot": want, "recorded": round(rate, 6)},
        )
        return
    for ep_index, rate in off:
        yield Finding(
            "FPS_MISMATCH",
            W,
            f"by its timestamps this recording runs at {rate:.4g} frames per second, the robot file says {want:g}",
            ep_index,
            {"robot": want, "recorded": round(rate, 6)},
        )


def _state(ds: Dataset, pos: int, width: int) -> np.ndarray | None:
    ep = ds.episodes[pos]
    if ep.length < 1 or STATE not in ep.frames:
        return None
    s = _as2d(ep.frames[STATE])
    return s.astype(np.float64) if s.shape[1] == width else None


def _extremes(ds: Dataset, width: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The lowest and highest value of every dimension, one row for each recording, and which recordings those are."""
    lo, hi, eps = [], [], []
    for pos in range(len(ds.episodes)):
        s = _state(ds, pos, width)
        if s is None:
            continue
        s = s[np.all(np.isfinite(s), axis=1)]
        if len(s):
            lo.append(s.min(axis=0))
            hi.append(s.max(axis=0))
            eps.append(pos)
    return np.array(lo), np.array(hi), eps


def _to_recorded_unit(pairs, lo, hi):
    """A URDF counts in radians and metres. When the recorded angles are far too large for that, they are degrees."""
    big = max((max(abs(lo[i]), abs(hi[i])) for j, i in pairs if j.unit == "rad"), default=0.0)
    return [(j.scaled(DEG, "deg") if j.unit == "rad" and big > 4 * math.pi else j, i) for j, i in pairs]


def _size(j: Joint) -> float | None:
    v = [abs(x) for x in (j.lower, j.upper) if x is not None]
    return max(v) if v and max(v) > 0 else None


def _wrong_unit(pairs, lo, hi) -> tuple[str, float] | None:
    """The whole recording is in another unit than its robot file says."""
    rows = [(j, _size(j), max(abs(lo[i]), abs(hi[i]))) for j, i in pairs if j.is_angle and _size(j)]
    if len(rows) < 3:
        return None
    ratio = np.array([v / s for _, s, v in rows])
    unit = rows[0][0].unit
    over, under = ratio > 6.0, ratio < 1.0 / 20.0
    if unit == "rad" and over.mean() >= 0.5 and np.max(ratio) > 15:
        r = float(np.median(ratio[over]))
        return (
            f"the robot file says radians, but the joint values are up to {np.max(ratio):.0f} times larger than its "
            "limits allow: they are degrees",
            r,
        )
    if unit == "deg" and under.mean() >= 0.8:
        fits = ratio * DEG
        if np.sort(fits)[-2] > 0.25 and fits.max() < 4.0:
            return (
                "the robot file says degrees, but no joint moves more than a few hundredths of its limits: the values "
                "are radians",
                float(np.median(ratio)),
            )
    return None


def _positions(ds: Dataset, pos: int, pairs, names: list[str], fps: float) -> Iterator[Finding]:
    s = _state(ds, pos, len(names))
    if s is None:
        return
    ep = ds.episodes[pos].index
    out, far, worst = [], False, ("", 0.0, 0.0, "")
    pinned: list[tuple[str, int, int]] = []
    for j, i in pairs:
        x = s[:, i]
        span = (j.upper - j.lower) if j.lower is not None and j.upper is not None else _size(j) or 1.0
        # Sensor noise at a hard stop is not a broken limit, and a gripper sits at one all the time.
        tol = 1e-6 * max(1.0, _size(j) or 1.0) + (0.01 if HAND.search(names[i]) else 5e-4) * span
        for bound, sign in ((j.upper, 1.0), (j.lower, -1.0)):
            if bound is None:
                continue
            past = sign * (x - bound)
            with np.errstate(invalid="ignore"):
                if np.any(past > tol):
                    m = float(np.nanmax(past))
                    if names[i] not in out:
                        out.append(names[i])
                    far |= m > 0.05 * span
                    if m / span > worst[1]:
                        worst = (names[i], m / span, float(x[int(np.nanargmax(past))]), f"{bound:.4g}")
                elif not HAND.search(names[i]):
                    exact = 2e-6 * max(1.0, abs(bound))  # as close as a stored 32-bit number gets
                    at = [(b, q) for b, q in _runs(np.abs(past) <= exact) if q - b >= max(3, int(0.1 * fps))]
                    if at:
                        b, q = max(at, key=lambda r: r[1] - r[0])
                        pinned.append((names[i], b, q - b))
    if far and len(out) >= max(3, 0.4 * len(pairs)):
        yield Finding(
            "ROBOT_MISMATCH",
            W,
            f"{len(out)} of {len(pairs)} joints ({_list(out)}) go past their limits: probably another robot than the one "
            "in the robot file, or another unit, order or zero of the joints",
            ep,
            {"joints": out},
        )
    if out:
        yield Finding(
            "POSITION_LIMIT",
            E if far else W,
            f"{_list(out)} {'goes' if len(out) == 1 else 'go'} past the position limit ('{worst[0]}' reaches {worst[2]:.4g}, its limit is {worst[3]})",
            ep,
            {"joints": out},
        )
    if pinned:
        n, b, k = max(pinned, key=lambda p: p[2])
        yield Finding(
            "POSITION_LIMIT_REACHED",
            W,
            f"'{n}' stays exactly at its position limit for {k} frames from frame {b}",
            ep,
            {"joints": sorted({p[0] for p in pinned}), "frame": b, "frames": k},
        )


def _speeds(ds: Dataset, pos: int, pairs, names: list[str], fps: float | None) -> Iterator[Finding]:
    if not fps or not any(j.max_speed for j, _ in pairs):
        return
    s = _state(ds, pos, len(names))
    if s is None or len(s) < 2:
        return
    ep = ds.episodes[pos]
    dt = np.full(len(s) - 1, 1.0 / fps)
    ts = ep.frames.get("timestamp")
    if ts is not None and len(ts) == len(s) and np.all(np.isfinite(ts)):
        # Over a gap the joint had longer to move: never call it faster than either clock says.
        gaps = np.diff(ts.astype(np.float64))
        dt = np.where((gaps > dt) & (gaps < 1e4 * dt), gaps, dt)
    step = np.abs(np.diff(s, axis=0))
    v = step / dt[:, None] / held_rows(step)
    out, worst = [], ("", 0.0, 0.0, 0.0, 0)
    for j, i in pairs:
        if not j.max_speed:
            continue
        with np.errstate(invalid="ignore"):
            hit = v[:, i] > j.max_speed * (1.0 + 1e-4)
        if hit.any():
            t = int(np.nanargmax(v[:, i]))
            out.append(names[i])
            if v[t, i] / j.max_speed > worst[1]:
                worst = (names[i], v[t, i] / j.max_speed, v[t, i], j.max_speed, t + 1)
    if out:
        yield Finding(
            "SPEED_LIMIT",
            E if worst[1] > 1.5 else W,
            f"{_list(out)} {'moves' if len(out) == 1 else 'move'} faster than the speed limit ('{worst[0]}' reaches {worst[2]:.4g} at frame {worst[4]}, its limit is {worst[3]:.4g})",
            ep.index,
            {"joints": out, "frame": worst[4], "times_limit": round(worst[1], 3)},
        )


def held_rows(step: np.ndarray) -> np.ndarray:
    """How many rows each reading is usually held for while the joint moves: 1 for a sensor that is read in
    every row, 2 for one read at half the rate, whose steps then cover two rows."""
    out = np.ones(step.shape[1])
    for j in range(step.shape[1]):
        gap = np.diff(np.flatnonzero(step[:, j]))
        gap = gap[gap <= 6]
        if len(gap) >= 20:
            out[j] = max(1.0, np.quantile(gap, 0.25))
    return out


def _efforts(ds: Dataset, eps: list[int], pairs, names: list[str]) -> Iterator[Finding]:
    limit = {i: j.max_effort for j, i in pairs if j.max_effort}
    if not limit:
        return
    for key, vi, pi in aligned_columns(ds, names, EFFORT_KEY):
        cols = [(int(k), int(i)) for k, i in zip(vi, pi, strict=True) if int(i) in limit]
        if not cols:
            continue
        peak: dict[int, dict[int, float]] = {}
        for pos in eps:
            f = _as2d(ds.episodes[pos].frames[key]).astype(np.float64)
            if f.shape[1] <= max(k for k, _ in cols):
                continue
            with np.errstate(invalid="ignore"):
                peak[pos] = {
                    i: float(np.nanmax(np.abs(f[:, k]))) if np.isfinite(f[:, k]).any() else 0.0 for k, i in cols
                }
        if not peak:
            continue
        ratio = np.array([max(p[i] for p in peak.values()) / limit[i] for _, i in cols])
        ratio = ratio[ratio > 0]
        if not len(ratio):
            continue
        middle = float(np.median(ratio))
        if (middle > 5.0 and ratio.max() > 20.0) or ratio.max() < 1.0 / 300.0:
            yield Finding(
                "UNIT_MISMATCH",
                E,
                f"the recorded efforts ('{key}') are {'far above' if middle > 1 else 'only a tiny part of'} what the robot "
                f"file allows (typically {middle:.3g} times the limit): they are in another unit",
                details={"column": key, "ratio": round(middle, 8)},
            )
            continue
        for pos, p in peak.items():
            out = [(names[i], p[i], limit[i]) for _, i in cols if p[i] > limit[i] * (1.0 + 1e-4)]
            if out:
                n, v, m = max(out, key=lambda o: o[1] / o[2])
                yield Finding(
                    "EFFORT_LIMIT",
                    E if v > 1.5 * m else W,
                    f"{_list([o[0] for o in out])} {'needs' if len(out) == 1 else 'need'} more than the effort limit ('{n}' reaches {v:.4g}, its limit is {m:.4g})",
                    ds.episodes[pos].index,
                    {"joints": [o[0] for o in out], "column": key},
                )
