"""What the measured state says about itself, and whether it fits the command.

Sensors that stand still, drop out to zero or jump; stretches of old readings written again; joints that are
swapped, turned around or shifted against their command; a "measurement" that is really a copy of the command;
one recording in another unit or from another robot; stored speeds that do not match the motion.

Two passes over the episodes. The first keeps a few numbers per episode and joint (its range, its typical step,
how it follows its command); the second looks for events, judged against what is normal for that joint in the
rest of the dataset. Columns are read through the frame store, so memory stays bounded as in the other checks.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from ..dataset import Dataset
from ..findings import Finding, Severity
from ..robot import plain_name
from . import Config
from .signals import KEYS, DimStats, _as2d, _runs, dataset_stats

E, W, I = Severity.ERROR, Severity.WARNING, Severity.INFO
ACTION, STATE = KEYS
DEG = 180.0 / math.pi
NOT_ANGLE = re.compile(
    r"(vel|vx|vy|vz|eff|torq|tau|curr|force|wrench|quat|rot6d|(^|[._])q[wxyz]$|(^|[._])[xyzuvw]$|(^|[._])r\d$|(^|[._])w[xyz]$"
    r"|tcp|eef|(^|[._])ee([._]|$)|pose|odom|base|height|width|gap|imu|gyro|acc|temp|volt|mps|carriage)",
    re.I,
)
HAND = re.compile(  # meets objects: may stall or shut
    r"(grip|finger|fingr|thumb|hand|claw|jaw|effector|pinch|suction|pinky|knuckle|polegar|dedo|(^|[._])(index|middle|ring|little)(\d|[._]|$))",
    re.I,
)
# Not where a joint is, but how it moves, pushes or feels: such readings may rest, saturate and jump.
NOT_PLACE = re.compile(
    r"(vel|eff(ort)?($|[._\d])|torq|tau($|[._\d])|current|force|wrench|pressure|tactile|touch|temp|volt|delta|imu|gyro|acc)",
    re.I,
)
# The orientation of a hand or camera in space, as angles or a rotation vector: it may be written several ways.
TILT = re.compile(r"(^|[._])(r[xyz]|w[xyz]|roll|pitch|yaw|rot(ation)?_?[xyz])(\.pos)?$", re.I)
JOINT_NAME = re.compile(r"(joint|shoulder|elbow|wrist|forearm|waist|hip|knee|ankle|flex|(^|[._])j\d)", re.I)
SPEED_KEY = re.compile(r"(^|[._/])(joint_?)?(vel|velocity|velocities|qvel|dq)([._]|$)", re.I)
EFFORT_KEY = re.compile(r"(^|[._/])(joint_?|arm_?)?(eff|effort|efforts|torque|torques|tau)([._]|$)", re.I)
ENDING = re.compile(r"[._](vel|velocity|qvel|dq|eff|effort|torque|tau)$", re.I)


@dataclass
class _Episode:
    """What the first pass keeps of one episode (arrays hold one value per state dimension)."""

    pos: int
    index: int
    lo: np.ndarray
    hi: np.ndarray
    step: np.ndarray  # high quantile of |change per frame|
    still: np.ndarray  # longest stretch of exactly equal readings, in frames
    mid: np.ndarray  # median of |value|
    offset: np.ndarray  # median of state - command (NaN without a command)
    miss: np.ndarray  # median of |state - command|
    spread: np.ndarray  # high quantile of |state - command - offset|
    corr: np.ndarray  # correlation of state and command
    same: np.ndarray  # share of fast frames where the state equals the command...
    late: np.ndarray  # ...or the command one row earlier
    stuck: np.ndarray  # farthest the command went during a stretch of equal readings
    rest: np.ndarray  # longest stretch of equal readings while the rest of the robot moved, in frames


@dataclass
class _Dims:
    names: list[str]
    st: DimStats
    pair: np.ndarray  # state dimension -> action dimension, -1 for none
    gripper: np.ndarray
    skip: np.ndarray  # constant, on/off or gripper dimensions: they jump and rest by design
    turn: np.ndarray  # a full turn in the dimension's unit (0 when it is not an angle)
    need: int = 8  # frames a reading must stand still to be looked at
    top: np.ndarray = field(default_factory=lambda: np.zeros(0))  # speed limit from the robot file (inf: not given)
    quats: list[int] = field(default_factory=list)  # first dimension of each rotation (quaternion) in the state
    tilt: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # angles of a rotation in space, not of a joint
    a_rng: np.ndarray = field(default_factory=lambda: np.zeros(0))
    eps: list[_Episode] = field(default_factory=list)
    step: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def rng(self) -> np.ndarray:
        return self.st.rng


def pair_dims(s_names: list[str], a_names: list[str], ds_w: int, da_w: int, named: bool) -> np.ndarray:
    """The action dimension that commands each state dimension: the same name, or the same place when
    both have as many dimensions and the names cannot tell. -1 where there is none."""
    out = np.full(ds_w, -1)
    if named and ds_w != da_w and _numbered(s_names) and _numbered(a_names):
        return out  # 'joint_3' of 54 and 'joint_3' of 36 need not be the same joint
    if named:
        for a_list, s_list in (
            (a_names, s_names),
            ([plain_name(n) for n in a_names], [plain_name(n) for n in s_names]),
        ):
            if len(set(a_list)) == len(a_list) and len(set(s_list)) == len(s_list):
                at = {n: i for i, n in enumerate(a_list)}
                hit = np.array([at.get(n, -1) for n in s_list])
                if np.any(hit >= 0):
                    return hit
    if ds_w == da_w:
        out = np.arange(ds_w)
    return out


def _numbered(names: list[str]) -> bool:
    """Names that only count: joint_0, joint_1, joint_2, ..."""
    m = [re.fullmatch(r"(.*?)[\[_.]?(\d+)\]?", n) for n in names]
    return all(m) and len({x.group(1) for x in m if x}) == 1


def _turns(names: list[str], st: DimStats, tilt: np.ndarray) -> np.ndarray:
    """A full turn per dimension: 2 pi or 360, by the name or how large the values are. 0 for what is no angle."""
    turn = np.zeros(len(names))
    big = np.maximum(np.abs(st.lo), np.abs(st.hi))
    joint = np.array([not NOT_ANGLE.search(n) for n in names], bool)
    for group in (joint & ~tilt, tilt):
        arm = group & ~st.gripper_mask() & st.active
        deg = bool(arm.any() and np.max(big[arm]) > 4 * math.pi)
        for j in np.flatnonzero(group):
            n = names[j].lower()
            turn[j] = 360.0 if n.endswith("deg") or (deg and not n.endswith("rad")) else 2 * math.pi
    return turn


def _still(x: np.ndarray) -> np.ndarray:
    """Longest run of equal consecutive readings per column, in frames."""
    n = len(x)
    if n < 2:
        return np.zeros(x.shape[1], int)
    i = np.arange(1, n)[:, None]
    last = np.maximum.accumulate(np.where(x[1:] != x[:-1], i, 0), axis=0)
    return (i - last).max(axis=0) + 1


def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    d = np.sqrt((x**2).sum(axis=0) * (y**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 1e-12, (x * y).sum(axis=0) / np.where(d > 1e-12, d, 1.0), np.nan)


def _arrays(ds: Dataset, pos: int, d: _Dims) -> tuple[np.ndarray, np.ndarray | None] | None:
    """State and command of one episode, or None when they cannot be judged (missing values and
    doubled frames are reported by other checks)."""
    ep = ds.episodes[pos]
    if ep.length < 4 or STATE not in ep.frames:
        return None
    s = _as2d(ep.frames[STATE])
    if s.shape[1] != len(d.names) or not np.all(np.isfinite(s)):
        return None
    fi = ep.frames.get("frame_index")
    if fi is not None and len(np.unique(fi)) < len(fi):
        return None
    a = _as2d(ep.frames[ACTION]) if ACTION in ep.frames else None
    if a is not None and not np.all(np.isfinite(a)):
        a = None
    s = s.astype(np.float64)
    for j in d.quats:  # q and -q are the same rotation: a change of sign is not a jump
        turned = np.sum(s[1:, j : j + 4] * s[:-1, j : j + 4], axis=1) < 0
        if turned.any():
            s[1:, j : j + 4] *= np.where(np.cumsum(turned) % 2 == 1, -1.0, 1.0)[:, None]
    return s, None if a is None else a.astype(np.float64)


def _quaternions(ds: Dataset, w: int) -> list[int]:
    """Where four neighbouring state dimensions have length 1 in every row (looked up in a few episodes)."""
    if w < 4:
        return []
    ok = np.ones(w - 3, bool)
    seen = 0
    for ep in ds.episodes[:: max(1, len(ds.episodes) // 8)]:
        if ep.length < 2 or STATE not in ep.frames:
            continue
        s = _as2d(ep.frames[STATE])
        if s.shape[1] != w or not np.all(np.isfinite(s)):
            continue
        sq = np.concatenate([np.zeros((len(s), 1)), np.cumsum(s.astype(np.float64) ** 2, axis=1)], axis=1)
        ok &= np.all(np.abs(sq[:, 4:] - sq[:, :-4] - 1.0) < 5e-3, axis=0)
        seen += 1
    out: list[int] = []
    for j in np.flatnonzero(ok).tolist() if seen else []:
        if not out or j >= out[-1] + 4:
            out.append(j)
    return out


def _left_behind(c: np.ndarray, need: int) -> float:
    """How far the command went while the reading stood still, not counting the last fifth of a second: an
    arm that starts late because of its lag is no fault."""
    c = c[: max(1, len(c) - int(0.8 * need))]
    return float(np.abs(c - c[0]).max())


def _prepare(ds: Dataset, cfg: Config) -> _Dims | None:
    st = dataset_stats(ds, STATE, cfg)
    if st is None:
        return None
    a_st = dataset_stats(ds, ACTION, cfg)
    names = list(st.names)
    if a_st is not None:
        named = bool(ds.feature_names(STATE)) and bool(ds.feature_names(ACTION))
        pair = pair_dims(names, list(a_st.names), len(st.rng), len(a_st.rng), named)
    else:
        pair = np.full(len(names), -1)
    grip = st.gripper_mask() | np.array([bool(HAND.search(n)) for n in names], bool)
    if not ds.feature_names(STATE) and len(names) == 14 and "aloha" in str(ds.info.get("robot_type")).lower():
        grip[[6, 13]] = True  # ALOHA's own order: six joints and a gripper per arm
    tilt = np.array([bool(TILT.search(n)) for n in names], bool)
    d = _Dims(
        names=names,
        st=st,
        pair=pair,
        gripper=grip,
        skip=~st.active | st.discrete | grip | np.array([bool(NOT_PLACE.search(n)) for n in names], bool),
        turn=_turns(names, st, tilt),
        tilt=tilt,
        a_rng=np.zeros(0) if a_st is None else a_st.rng,
        need=max(6, int(round(0.25 * (ds.fps or 30.0)))),
        quats=_quaternions(ds, len(names)),
    )
    d.top = np.full(len(names), np.inf)
    if cfg.robot is not None and cfg.robot.unit_known:
        for joint, j in zip(cfg.robot.joints, cfg.robot.match(ds.feature_names(STATE), len(names)), strict=True):
            if j is not None and joint.max_speed:
                d.top[j] = joint.max_speed
    for pos in range(len(ds.episodes)):
        got = _arrays(ds, pos, d)
        if got is not None:
            d.eps.append(_summary(pos, ds.episodes[pos].index, *got, d))
    if not d.eps:
        return None
    # The usual step of each joint: the middle recording's, so one broken recording cannot set it.
    steps = np.stack([e.step for e in d.eps])
    with np.errstate(invalid="ignore"):
        d.step = np.array([np.median(c[c > 0]) if np.any(c > 0) else 0.0 for c in steps.T])
    return d


def _summary(pos: int, index: int, s: np.ndarray, a: np.ndarray | None, d: _Dims) -> _Episode:
    w = s.shape[1]
    nan = np.full(w, np.nan)
    out = _Episode(
        pos=pos,
        index=index,
        lo=s.min(axis=0),
        hi=s.max(axis=0),
        step=np.quantile(np.abs(np.diff(s, axis=0)), 0.995, axis=0),
        still=_still(s),
        mid=np.median(np.abs(s), axis=0),
        offset=nan.copy(),
        miss=nan.copy(),
        spread=nan.copy(),
        corr=nan.copy(),
        same=nan.copy(),
        late=nan.copy(),
        stuck=nan.copy(),
        rest=np.zeros(w, int),
    )
    step = np.abs(np.diff(s, axis=0))
    moving = np.count_nonzero((step > 5e-4 * d.rng) & ~d.skip, axis=1)
    for j in np.flatnonzero((out.still >= d.need) & ~d.skip):
        for b, q in _runs(step[:, j] == 0):
            if q + 1 - b >= d.need and np.median(moving[b:q]) >= 2:
                out.rest[j] = max(out.rest[j], q + 1 - b)
    js = np.flatnonzero(d.pair >= 0)
    if a is None or not len(js) or a.shape[1] <= int(d.pair[js].max()):
        return out
    c, x = a[:, d.pair[js]], s[:, js]
    out.offset[js] = np.median(x - c, axis=0)
    out.miss[js] = np.median(np.abs(x - c), axis=0)
    out.spread[js] = np.quantile(np.abs(x - c - out.offset[js]), 0.98, axis=0)
    out.corr[js] = _corr(x, c)
    # A copy is judged on the fastest fifth of the command's motion: at rest an honest reading can equal its command too.
    move = np.abs(np.diff(c, axis=0))
    tol = 1e-6 * np.maximum(1.0, np.abs(c))
    for k, j in enumerate(js):
        m = move[:, k]
        if np.count_nonzero(m) < 20:
            continue
        fast = np.flatnonzero(m >= max(np.quantile(m, 0.8), 1e-12)) + 1  # rows where the command has just moved
        out.same[j] = np.mean(np.abs(x[fast, k] - c[fast, k]) <= tol[fast, k])
        out.late[j] = np.mean(np.abs(x[fast, k] - c[fast - 1, k]) <= tol[fast, k])
    for k, j in enumerate(js):
        out.stuck[j] = 0.0
        if out.still[j] >= d.need and not d.skip[j]:
            for b, q in _runs(step[:, j] == 0):
                if q + 1 - b >= d.need:
                    out.stuck[j] = max(out.stuck[j], _left_behind(c[b : q + 1, k], d.need))
    return out


def check(ds: Dataset, cfg: Config) -> Iterator[Finding]:
    d = _prepare(ds, cfg)
    if d is None:
        return
    fps = ds.fps or 30.0
    follow = _followers(d)
    yield from _copies(d)
    broken: set[int] = set()  # episodes already explained as a whole (another unit or another robot)
    for f in _odd_recordings(d, follow):
        broken.add(f.episode if f.episode is not None else -1)
        yield f
    yield from _dead_joints(ds, d, cfg)
    yield from _unit_vectors(ds, d)
    yield from _speeds(ds, d, fps)
    for e in d.eps:
        got = _arrays(ds, e.pos, d)
        if got is None:
            continue
        s, a = got
        if e.index not in broken:
            yield from _against_command(e, s, a, d, follow)
        yield from _events(ds, e, s, a, d, follow, fps)


def _list(names: list[str], most: int = 4) -> str:
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


# ---------------------------------------------------------------------------
# The state against the command


def _followers(d: _Dims) -> np.ndarray:
    """Joints that follow their command closely in most recordings, so that one that does not stands out.
    On a robot where most joints do not (a slow arm, or actions that are not positions), none is trusted."""
    corr = np.stack([e.corr for e in d.eps])
    miss = np.stack([e.miss for e in d.eps])
    out = np.zeros(len(d.names), bool)
    judged = 0
    for j in np.flatnonzero((d.pair >= 0) & ~d.gripper & d.st.active):
        c, m = corr[:, j], miss[:, j]
        c = c[np.isfinite(c)]
        if len(c):
            judged += 1
            out[j] = np.median(c) > 0.9 and np.median(m[np.isfinite(m)]) < 0.15 * d.rng[j]
    return out if out.sum() >= max(2, 0.5 * judged) else np.zeros(len(d.names), bool)


def _copies(d: _Dims) -> Iterator[Finding]:
    """The measured state equals the command, value for value, even while the robot moves fast."""
    for what, how in (("same", "in every row"), ("late", "one row later")):
        share = np.stack([getattr(e, what) for e in d.eps])
        seen = np.isfinite(share)
        copied = seen & (share >= 0.98)
        judged = [j for j in range(share.shape[1]) if seen[:, j].any()]
        if not judged:
            continue
        whole = [j for j in judged if copied[:, j].sum() >= max(1, 0.9 * seen[:, j].sum())]
        arm = [j for j in judged if not d.gripper[j]]
        if arm and all(j in whole for j in arm):
            yield Finding(
                "STATE_COPIES_ACTION",
                W,
                f"the measured positions are an exact copy of the commands ({how}): nothing in the state was "
                "measured, or the actions were made from it",
                details={"joints": [d.names[j] for j in whole], "rows_later": int(what == "late")},
            )
            return
        some = [j for j in whole if not d.gripper[j]]
        if some:
            yield Finding(
                "STATE_COPIES_ACTION",
                W,
                f"the measured position is an exact copy of the command ({how}) for {_list([d.names[j] for j in some])}, "
                "while the other joints are really measured",
                details={"joints": [d.names[j] for j in some], "rows_later": int(what == "late")},
            )
        if len(d.eps) < 2:
            continue
        for e, row, ok in zip(d.eps, copied, seen, strict=True):
            js = [j for j in arm if row[j] and j not in whole]
            if js and len(js) >= 0.5 * sum(bool(ok[j]) for j in arm):
                yield Finding(
                    "STATE_COPIES_ACTION",
                    W,
                    f"the measured positions are an exact copy of the commands ({how}) in this recording only",
                    e.index,
                    {"joints": [d.names[j] for j in js], "rows_later": int(what == "late")},
                )


def _against_command(
    e: _Episode, s: np.ndarray, a: np.ndarray | None, d: _Dims, follow: np.ndarray
) -> Iterator[Finding]:
    """Joints whose reading sits far from their command while the rest of the robot follows: turned around,
    swapped with another joint, or shifted. Only for robots whose joints clearly follow their commands."""
    if a is None or np.all((e.hi - e.lo)[~d.skip] < 0.01 * d.rng[~d.skip]):
        return  # a state that never changes at all is STATE_FROZEN
    js = [j for j in np.flatnonzero(d.pair >= 0) if not d.gripper[j] and np.isfinite(e.miss[j])]
    if any(q <= j < q + 4 for q in d.quats for j in js):
        js = [j for j in js if not any(q <= j < q + 4 for q in d.quats)]
    sure = [j for j in js if follow[j]]
    if len(sure) < 3 or len(sure) < 0.5 * len(js):
        return
    n = len(s)
    for b, q in ((0, n), (0, n // 2), (n // 2, n)) if n >= 40 else ((0, n),):
        said = list(_misfits(s[b:q], a[b:q], js, d, whole=(b, q) == (0, n)))
        for code, msg, joints in said:
            where = (
                ""
                if (b, q) == (0, n)
                else " in the first half of the recording"
                if b == 0
                else " in the second half of the recording"
            )
            yield Finding(code, W, msg + where, e.index, {"joints": joints})
        if said:
            return


def _misfits(
    s: np.ndarray, a: np.ndarray, js: list[int], d: _Dims, whole: bool
) -> Iterator[tuple[str, str, list[str]]]:
    c = {j: a[:, d.pair[j]] for j in js}
    off = {j: float(np.median(s[:, j] - c[j])) for j in js}
    miss = {j: float(np.median(np.abs(s[:, j] - c[j]))) for j in js}
    offs = {j: np.array([x.offset[j] for x in d.eps if np.isfinite(x.offset[j])]) for j in js}
    usual = {j: float(np.median(offs[j])) for j in js}
    # A robot that sags under gravity sits a few degrees off in every recording: only a clear shift counts there.
    # A recording that differs from the robot's own usual offset is judged more strictly.
    big = {j: max(0.10 * d.rng[j], d.turn[j] / 36.0) for j in js}
    odd = {j: max(0.05 * d.rng[j], d.turn[j] / 60.0, 6.0 * float(np.median(np.abs(offs[j] - usual[j])))) for j in js}
    # Several joints far off in every recording: state and command simply count from different zeros here.
    if sum(abs(usual[j]) > big[j] for j in js) >= 3:
        big = {j: max(big[j], 2.0 * abs(usual[j])) for j in js}
    bad = [j for j in js if miss[j] > big[j] or (len(d.eps) >= 3 and abs(off[j] - usual[j]) > odd[j])]
    if not bad:
        return
    left, said = list(bad), []
    for j in bad:
        if j not in left:
            continue
        r = _corr(s[:, [j]], c[j][:, None])[0]
        if float(np.median(np.abs(s[:, j] + c[j]))) < 0.3 * miss[j] and (r < -0.8 or not np.isfinite(r)):
            left.remove(j)
            said.append(("JOINT_SIGN_FLIPPED", f"'{d.names[j]}' moves the opposite way to its command", [d.names[j]]))
            continue
        for k in left:
            if k == j:
                continue
            crossed = float(np.median(np.abs(s[:, j] - c[k])) + np.median(np.abs(s[:, k] - c[j])))
            fit = np.array([_corr(s[:, [x]], c[y][:, None])[0] for x, y in ((j, k), (k, j), (j, j), (k, k))])
            fit = np.where(np.isfinite(fit), fit, 0.0)
            if crossed < 0.35 * (miss[j] + miss[k]) and fit[:2].sum() > fit[2:].sum() + 0.1:
                left.remove(j)
                left.remove(k)
                pair = [d.names[j], d.names[k]]
                said.append(("JOINTS_SWAPPED", f"'{pair[0]}' and '{pair[1]}' follow each other's command", pair))
                break
    if whole:
        for j in list(left):
            around = float(np.median(np.abs(s[:, j] - c[j] - off[j])))
            r = _corr(s[:, [j]], c[j][:, None])[0]
            if around < 0.35 * abs(off[j]) and (r > 0.8 or np.ptp(c[j]) < 0.05 * d.rng[j]):
                left.remove(j)
                amount = _amount(off[j], d.turn[j])
                said.append(
                    ("JOINT_OFFSET", f"'{d.names[j]}' reads {amount} away from its command all the time", [d.names[j]])
                )
        if len(bad) >= max(3, 0.5 * len(js)):  # most joints: not one bad joint but another robot
            if _only_late(s, c, bad, miss):
                return
            names = [d.names[j] for j in bad]
            yield (
                "ROBOT_MISMATCH",
                f"{len(bad)} of {len(js)} joints ({_list(names)}) do not follow their commands as they do in the other "
                "recordings: probably another robot, or another order or zero of the joints",
                names,
            )
            return
    for code, msg, joints in said:
        yield code, f"{msg}, while the other joints follow theirs", joints


def _only_late(s: np.ndarray, c: dict[int, np.ndarray], js: list[int], miss: dict[int, float]) -> bool:
    """The state fits its command after a shift in time: a late stream, which the lag check reports."""
    n = len(s)
    for k in range(2, min(n // 3, 60)):
        for late, early in ((slice(k, n), slice(0, n - k)), (slice(0, n - k), slice(k, n))):
            if np.mean([np.median(np.abs(s[late, j] - c[j][early])) / miss[j] for j in js]) < 0.35:
                return True
    return False


def _amount(x: float, turn: float) -> str:
    if turn == 0:
        return f"{abs(x):.3g}"
    return f"{abs(x) * 360.0 / turn:.1f} degrees"


# ---------------------------------------------------------------------------
# One recording against the others


def _odd_recordings(d: _Dims, follow: np.ndarray) -> Iterator[Finding]:
    """A recording whose joints move in another unit, or in places no other recording touches."""
    n = len(d.eps)
    if n < 3:
        return
    js = np.flatnonzero(~d.st.discrete & ~d.gripper)
    if len(js) < 3:
        return
    mid = np.stack([np.maximum(np.abs(e.lo), np.abs(e.hi))[js] for e in d.eps])
    lo, hi = np.stack([e.lo[js] for e in d.eps]), np.stack([e.hi[js] for e in d.eps])
    for i, e in enumerate(d.eps):
        if np.all((e.hi - e.lo)[js] < 0.01 * d.rng[js]):
            continue  # it never moves at all, which other checks report
        rest = np.arange(n) != i
        other = np.median(mid[rest], axis=0)
        use = (other > 1e-6) & (mid[i] > 1e-6)
        if use.sum() >= 3:
            ratio = np.log(mid[i][use] / other[use])
            for sign, what in ((1.0, "larger"), (-1.0, "smaller")):
                near = np.abs(ratio * sign - math.log(DEG)) < math.log(3.0)
                if near.mean() >= 0.7 and abs(np.median(ratio) * sign - math.log(DEG)) < math.log(1.8):
                    yield Finding(
                        "UNIT_MISMATCH",
                        E,
                        f"the joint values are about 57 times {what} than in the other recordings: this one is in "
                        f"{'degrees, the others in radians' if sign > 0 else 'radians, the others in degrees'}",
                        e.index,
                    )
                    break
            else:
                yield from _elsewhere(e, i, rest, lo, hi, js, d)


def _elsewhere(e, i, rest, lo, hi, js, d: _Dims) -> Iterator[Finding]:
    a, b = lo[rest].min(axis=0), hi[rest].max(axis=0)
    size = np.maximum(b - a, 1e-9)
    gap = np.maximum(lo[i] - b, a - hi[i]) / size
    real = np.maximum(size, hi[i] - lo[i]) > np.where(
        d.turn[js] > 0, d.turn[js] / 180.0, 0.02 * np.maximum(np.abs(b), 1e-9)
    )
    out = [d.names[j] for j, g, r in zip(js, gap, real, strict=True) if r and g > 0.15]
    if len(out) >= max(2, 0.3 * real.sum()):
        yield Finding(
            "ROBOT_MISMATCH",
            W,
            f"{len(out)} of {int(real.sum())} joints ({_list(out)}) stay where no other recording ever goes: "
            "probably another robot, or another order or zero of the joints",
            e.index,
            {"joints": out},
        )


def _dead_joints(ds: Dataset, d: _Dims, cfg: Config) -> Iterator[Finding]:
    """Joints that never move in any recording although they are commanded to."""
    if len(d.a_rng) == 0:
        return
    out = []
    for j in np.flatnonzero(d.pair >= 0):
        if d.gripper[j] or d.st.hi[j] - d.st.lo[j] > 1e-9:
            continue
        need = d.turn[j] / 120.0 if d.turn[j] else 0.0  # 3 degrees
        if d.a_rng[d.pair[j]] > max(need, 1e-6):
            out.append(d.names[j])
    others = [j for j in np.flatnonzero(d.pair >= 0) if d.st.hi[j] - d.st.lo[j] > 1e-9]
    if out and others:
        yield Finding(
            "JOINT_DEAD",
            W,
            f"{_list(out)}: the reading is the same number in every recording although the command moves",
            details={"joints": out},
        )


def _unit_vectors(ds: Dataset, d: _Dims) -> Iterator[Finding]:
    """Three or four columns named as joints that always have length 1: a direction or a rotation in space."""
    w = len(d.names)
    named = [
        bool(JOINT_NAME.search(n)) and not NOT_ANGLE.search(n) and not g
        for n, g in zip(d.names, d.gripper, strict=True)
    ]
    if d.st.names and not ds.feature_names(STATE):
        return
    cand = {
        (j, k)
        for k in (3, 4)
        for j in range(w - k + 1)
        if all(named[j : j + k]) and np.sum(d.st.hi[j : j + k] - d.st.lo[j : j + k] > 0.02) >= 2
    }
    for e in d.eps:
        if not cand:
            return
        s = _as2d(ds.episodes[e.pos].frames[STATE])
        for j, k in list(cand):
            r = np.linalg.norm(s[:, j : j + k].astype(np.float64), axis=1)
            if np.any(np.abs(r - 1.0) > 2e-3):
                cand.discard((j, k))
    done: set[int] = set()
    for j, k in sorted(cand, key=lambda c: (-c[1], c[0])):
        if done & set(range(j, j + k)):
            continue
        done |= set(range(j, j + k))
        what = "a direction in space" if k == 3 else "a rotation (quaternion)"
        yield Finding(
            "NOT_JOINT_ANGLES",
            W,
            f"{', '.join(d.names[j : j + k])} always have length 1 together: they hold {what}, not joint angles",
            details={"joints": d.names[j : j + k]},
        )


# ---------------------------------------------------------------------------
# Stored speeds


def aligned_columns(ds: Dataset, names: list[str], kind: re.Pattern) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Columns of a kind (speeds, efforts) that belong to the joints of the state: (column, its
    dimensions, the state dimensions they belong to)."""
    out = []
    w = len(names)
    pos = [j for j, n in enumerate(names) if not NOT_ANGLE.search(n)]
    arm = [j for j in pos if "grip" not in names[j].lower()]
    for key in sorted(ds.data_columns):
        if key in KEYS or key.startswith("action") or not kind.search(key) or key not in ds.episodes[0].frames:
            continue
        v = ds.episodes[0].frames[key]
        if v.ndim != 2:
            continue
        for js in (list(range(w)), pos, arm):
            if len(js) == v.shape[1]:
                out.append((key, np.arange(len(js)), np.array(js)))
                break
    at = {plain_name(n): j for j, n in enumerate(names) if not SPEED_KEY.search(n) and not EFFORT_KEY.search(n)}
    own = [(j, at.get(plain_name(ENDING.sub("", n)))) for j, n in enumerate(names) if kind.search(n)]
    own = [(j, p) for j, p in own if p is not None and p != j]
    if own:
        out.append((STATE, np.array([j for j, _ in own]), np.array([p for _, p in own])))
    return out


def _speeds(ds: Dataset, d: _Dims, fps: float) -> Iterator[Finding]:
    """Stored joint speeds against the motion of the stored positions."""
    for key, vi, pi in aligned_columns(ds, d.names, SPEED_KEY):
        slope: list[list[float]] = [[] for _ in vi]
        zero = np.zeros(len(vi), int)
        judged = np.zeros(len(vi), int)
        for e in d.eps:
            ep = ds.episodes[e.pos]
            s, v = _as2d(ep.frames[STATE]).astype(np.float64), _as2d(ep.frames[key]).astype(np.float64)
            if len(v) != len(s) or not np.all(np.isfinite(v)) or v.shape[1] <= vi.max():
                continue
            real = np.zeros_like(s[:, pi])
            real[1:-1] = (s[2:, pi] - s[:-2, pi]) * fps / 2.0
            v = v[:, vi]
            for k in range(len(vi)):
                r = np.abs(real[:, k])
                if d.skip[pi[k]] or r.max() < 0.05 * d.rng[pi[k]]:
                    continue
                fast = r >= np.quantile(r, 0.8)
                judged[k] += 1
                zero[k] += not np.any(v[:, k])
                c = float(_corr(real[:, k : k + 1], v[:, k : k + 1])[0])
                if np.isfinite(c) and c > 0.6:
                    slope[k].append(float(np.median(np.abs(v[fast, k])) / max(np.median(r[fast]), 1e-12)))
        dead = [d.names[pi[k]] for k in range(len(vi)) if judged[k] and zero[k] >= max(1, 0.9 * judged[k])]
        alive = [k for k in range(len(vi)) if judged[k] and not zero[k]]
        if dead:
            yield Finding(
                "SPEED_MISMATCH",
                W,
                f"the stored speed ('{key}') is always 0 for {_list(dead)} although {'it moves' if len(dead) == 1 else 'they move'}",
                details={"column": key, "joints": dead},
            )
        k = [float(np.median(slope[i])) for i in alive if slope[i]]
        if k and not 0.2 < float(np.median(k)) < 5.0:
            f = float(np.median(k))
            guess = " (degrees against radians)" if abs(abs(math.log(f)) - math.log(DEG)) < math.log(1.6) else ""
            yield Finding(
                "SPEED_MISMATCH",
                W,
                f"the stored speeds ('{key}') are {f:.3g} times the speed of the stored positions: another unit{guess}",
                details={"column": key, "ratio": round(f, 6)},
            )


# ---------------------------------------------------------------------------
# Events inside one recording


def _events(
    ds: Dataset, e: _Episode, s: np.ndarray, a: np.ndarray | None, d: _Dims, follow: np.ndarray, fps: float
) -> Iterator[Finding]:
    n = len(s)
    ds_ = np.diff(s, axis=0)
    step = np.abs(ds_)
    norm = np.maximum(d.step, 0.002 * d.rng)
    use = ~d.skip
    told: set[int] = set()  # rows whose jump is already explained
    # The smallest step a sensor can tell: one count of a coarse encoder is not a jump.
    count = np.min(np.where(step > 0, step, np.inf), axis=0)
    norm = np.maximum(norm, np.where(np.isfinite(count), count, 0.0))

    # A stretch of rows that repeats the rows just before it, although the robot was moving.
    for b, k, m in _repeats(s, use, d):
        told.update((b, b + m))
        yield Finding(
            "REPEATED_ROWS",
            W,
            f"{m} rows from frame {b} repeat the readings of {k} frames earlier exactly: old values under new times",
            e.index,
            {"frame": b, "rows": m, "frames_earlier": k},
        )

    # Readings that drop to exactly 0.
    lost: dict[int, tuple[int, int]] = {}
    for j in np.flatnonzero(use):
        z = s[:, j] == 0.0
        if not z.any() or z.all():
            continue
        for b, q in _runs(z):
            before = s[b - 1, j] if b > 0 else 0.0
            after = s[q, j] if q < n else 0.0
            big = max(6 * norm[j], 0.03 * d.rng[j])
            small = max(1.5 * norm[j], 0.01 * d.rng[j])
            if 0 < b and q < n:  # out and back
                hole = min(abs(before), abs(after)) > (small if before * after > 0 and q - b <= 3 else big)
            elif b > 0:  # until the end
                hole = abs(before) > big
            else:  # from the start: a sensor that came on late
                hole = q > 2 and abs(after) > big
            if hole:
                lost[j] = (b, q)
                told.update((b, q))
                break
    if lost:
        names = [d.names[j] for j in lost]
        b, q = next(iter(lost.values()))
        long = max(y - x for x, y in lost.values())
        yield Finding(
            "SENSOR_DROPOUT",
            E if long >= fps else W,
            f"{_list(names)} {'reads' if len(names) == 1 else 'read'} exactly 0 "
            + (
                f"from frame {b} to the end"
                if q == n and long > 1
                else f"for {long} frame{'s' if long > 1 else ''} at frame {b}"
            )
            + ", in the middle of other values",
            e.index,
            {"joints": names, "frame": b, "frames": long},
        )

    # Readings that stand still while the command moves on, or that catch up in one step.
    frozen: dict[int, tuple[int, int]] = {}
    for j in np.flatnonzero(use & (e.still >= d.need)):
        if j in lost:
            continue
        others = [x for x in d.eps if x is not e]
        edge = 0.005 * d.rng[j]
        for b, q in _runs(step[:, j] == 0):
            q += 1  # readings b..q-1 are equal
            if q - b < d.need or (b == 0 and q == n):
                continue
            hit = (
                q < n
                and step[q - 1, j] > max(4 * norm[j], 0.03 * d.rng[j], d.turn[j] / 240.0)
                and _alone(ds_[:, j], q - 1)
            )
            v = s[b, j]
            if not hit and a is not None and follow[j]:
                c = a[b:q, d.pair[j]]
                far = _left_behind(c, d.need)
                known = max((float(x.stuck[j]) for x in others if np.isfinite(x.stuck[j])), default=0.0)
                least = (
                    max(0.05 * d.rng[j], d.turn[j] / 180.0)
                    if len(others) >= 2
                    else max(0.12 * d.rng[j], d.turn[j] / 60.0)
                )
                # Pressed against the end of its travel, a joint stands still honestly.
                pressed = (v >= d.st.hi[j] - edge and c.max() > v) or (v <= d.st.lo[j] + edge and c.min() < v)
                hit = far > max(2.5 * known, least, 3 * norm[j]) and not pressed
            elif not hit and q == n and len(others) >= 2:
                # No command to go by: still to the end, for much longer than ever before while the rest moves.
                known = max(int(x.rest[j]) for x in others)
                hit = q - b >= fps and q - b > 5 * max(known, 1) and e.rest[j] >= q - b
            if hit:
                frozen[j] = (b, q)
                told.update((b, q))
                break
    if frozen:
        names = [d.names[j] for j in frozen]
        b, q = max(frozen.values(), key=lambda r: r[1] - r[0])
        every = len(frozen) >= max(2, 0.8 * np.count_nonzero(use & (e.hi - e.lo > 0.01 * d.rng)))
        yield Finding(
            "JOINT_FROZEN",
            W,
            f"{'all joints' if every else _list(names)} {'stand' if every or len(names) > 1 else 'stands'} still for {q - b} frames from frame {b} "
            f"({(q - b) / fps:.1f} s) while the robot moves on",
            e.index,
            {"joints": names, "frame": b, "frames": q - b},
        )

    # The same rotation written another way: not a fault, but a jump for a network.
    other = _rewritten(ds, e, s, step, d)
    if other:
        names = [d.names[j] for j in other]
        at = min(int(r[0]) for r in other.values())
        yield Finding(
            "ROTATION_WRAP",
            I,
            f"from frame {at + 1}, the rotation in {_list(names)} is written another way (the opposite sign, or a full turn "
            "away): the same rotation, but a jump for a network. Keep one form",
            e.index,
            {"dims": names, "frame": at + 1, "times": max(len(r) for r in other.values())},
        )

    # Steps no joint makes: a full turn at once, or a jump far beyond its usual speed.
    turned, jumped = {}, {}
    for j in np.flatnonzero(use):
        told_here = set((other[int(j)] + 1).tolist()) if int(j) in other else set()
        if d.turn[j] and not d.tilt[j]:
            t = np.flatnonzero(np.abs(step[:, j] - d.turn[j]) < 0.03 * d.turn[j])
            if len(t):
                turned[j] = int(t[0]) + 1
        # Fast, but within the speed limit the robot file gives: the joint can do that.
        can = d.top[j] / fps if np.isfinite(d.top[j]) else 0.0
        big = np.flatnonzero(step[:, j] > max(8 * norm[j], 0.06 * d.rng[j], d.turn[j] / 240.0, can))
        for t in big[:50]:
            row = int(t) + 1
            if row not in told and row not in told_here and j not in turned and _alone(ds_[:, j], int(t)):
                jumped[j] = int(t) + 1
                break
    if turned:
        names = [d.names[j] for j in turned]
        yield Finding(
            "ANGLE_WRAP",
            W,
            f"{_list(names)} jump{'s' if len(names) == 1 else ''} by a full turn at frame {next(iter(turned.values()))}: "
            "unwrap the angle before training",
            e.index,
            {"joints": names, "frame": next(iter(turned.values()))},
        )
    if jumped:
        names = [d.names[j] for j in jumped]
        at = next(iter(jumped.values()))
        yield Finding(
            "STATE_JUMP",
            W,
            f"the measured position of {_list(names)} jumps in one frame (frame {at}), far faster than it ever moves",
            e.index,
            {"joints": names, "frame": at},
        )


def _rewritten(ds: Dataset, e: _Episode, s: np.ndarray, step: np.ndarray, d: _Dims) -> dict[int, np.ndarray]:
    """Rotation dimensions and the steps at which the rotation is written another way: a quaternion that
    changes sign, an angle that goes round, or a rotation vector that turns to its other side."""
    out: dict[int, np.ndarray] = {}
    raw = ds.episodes[e.pos].frames[STATE]
    for q in d.quats:
        x = raw[:, q : q + 4].astype(np.float64)
        at = np.flatnonzero(np.sum(x[1:] * x[:-1], axis=1) < 0)
        if len(at):
            out.update({j: at for j in range(q, q + 4)})
    for j in np.flatnonzero(d.tilt & (d.turn > 0)):
        at = np.flatnonzero(np.abs(step[:, j] - d.turn[j]) < 0.05 * d.turn[j])
        if len(at):
            out[int(j)] = at
    for j in range(len(d.names) - 2):
        if not np.all(d.tilt[j : j + 3]):
            continue
        v = s[:, j : j + 3]
        size = np.linalg.norm(v[:-1], axis=1)
        flip = v[:-1] * (1.0 - d.turn[j] / np.maximum(size, 1e-9))[:, None]
        moved = np.linalg.norm(v[1:] - v[:-1], axis=1)
        at = np.flatnonzero((moved > d.turn[j] / 4) & (np.linalg.norm(v[1:] - flip, axis=1) < 0.3 * moved))
        if len(at):
            out.update({k: at for k in range(j, j + 3)})
    return out


def _alone(change: np.ndarray, t: int, around: int = 4, times: float = 4.0) -> bool:
    """A change at t much larger than every change next to it. The way back of a short false reading may be as
    large; a second large change in the same direction means the joint is simply moving fast."""
    lo, hi = max(0, t - around), min(len(change), t + around + 1)
    near = np.delete(change[lo:hi], t - lo)
    size = np.abs(near)
    if len(near) > 2:
        k = int(np.argmax(size))
        if near[k] * change[t] < 0 and size[k] > 0.5 * abs(change[t]):
            size = np.delete(size, k)
    return bool(abs(change[t]) > times * (size.max() if len(size) else 0.0))


def _repeats(s: np.ndarray, use: np.ndarray, d: _Dims, need: int = 5) -> list[tuple[int, int, int]]:
    """(first row, frames earlier, rows) of stretches that repeat earlier rows exactly while in motion."""
    n = len(s)
    if use.sum() < 2 or n < 2 * need:
        return []
    x = np.ascontiguousarray(s[:, use])
    _, code = np.unique(x, axis=0, return_inverse=True)
    code = code.ravel()
    if len(np.unique(code)) == n:
        return []
    last: dict[int, int] = {}
    back = np.zeros(n, int)  # how many frames earlier the same row was last seen
    for i, c in enumerate(code.tolist()):
        back[i] = i - last[c] if c in last else 0
        last[c] = i
    out = []
    cuts = np.flatnonzero(np.diff(back)) + 1
    for b, q in zip(np.r_[0, cuts].tolist(), np.r_[cuts, n].tolist(), strict=True):
        k = int(back[b])
        if k >= need and q - b >= need and len(np.unique(code[b:q])) >= max(need, 0.8 * (q - b)):
            moved = np.ptp(x[b:q], axis=0) > 0.01 * d.rng[use]
            if moved.sum() >= 2:
                out.append((b, k, q - b))
    return out[:5]
