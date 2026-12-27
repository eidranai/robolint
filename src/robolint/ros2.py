"""Reading ROS 2 bags (MCAP) as a LeRobot dataset, without a ROS installation.

Each bag is one episode: a single .mcap file, or a rosbag2 folder (metadata.yaml next to one or
more .mcap files, as `ros2 bag record` writes them). The state topic sets the frame clock; every
frame takes the latest action published at or before it, so dropped and late messages show up in
the timing checks exactly as they happened. Timestamps come from message headers when they are
set, otherwise from the time the message was logged.

Topics are picked automatically (see `pick_topics`) unless given. Supported message types:
sensor_msgs/JointState, sensor_msgs/Joy, std_msgs/Float32MultiArray and Float64MultiArray,
trajectory_msgs/JointTrajectory, geometry_msgs/Twist and TwistStamped, geometry_msgs/Pose and
PoseStamped. Camera topics are listed in the report but their images are not checked yet.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .dataset import DatasetError

CONVERTER_VERSION = 2
ACTION_HINT = re.compile(r"(command|cmd|action|leader|target|goal|joy|teleop|setpoint|desired)", re.I)
IMAGE_TYPES = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}


def _xyz(v: Any) -> list[float]:
    return [float(v.x), float(v.y), float(v.z)]


def _joint_state(m: Any) -> tuple[list[str], list[float]]:
    return list(m.name), [float(x) for x in m.position]


def _array(m: Any) -> tuple[list[str], list[float]]:
    return [], [float(x) for x in m.data]


def _trajectory(m: Any) -> tuple[list[str], list[float]]:
    pts = m.points
    return list(m.joint_names), ([float(x) for x in pts[0].positions] if pts else [])


def _twist(m: Any) -> tuple[list[str], list[float]]:
    t = getattr(m, "twist", m)
    names = ["linear.x", "linear.y", "linear.z", "angular.x", "angular.y", "angular.z"]
    return names, _xyz(t.linear) + _xyz(t.angular)


def _pose(m: Any) -> tuple[list[str], list[float]]:
    p = getattr(m, "pose", m)
    q = p.orientation
    names = ["x", "y", "z", "qx", "qy", "qz", "qw"]
    return names, _xyz(p.position) + [float(q.x), float(q.y), float(q.z), float(q.w)]


def _joy(m: Any) -> tuple[list[str], list[float]]:
    axes = [float(x) for x in m.axes]
    buttons = [float(x) for x in m.buttons]
    return [f"axis{i}" for i in range(len(axes))] + [f"button{i}" for i in range(len(buttons))], axes + buttons


EXTRACT: dict[str, Callable[[Any], tuple[list[str], list[float]]]] = {
    "sensor_msgs/msg/JointState": _joint_state,
    "sensor_msgs/msg/Joy": _joy,
    "std_msgs/msg/Float64MultiArray": _array,
    "std_msgs/msg/Float32MultiArray": _array,
    "trajectory_msgs/msg/JointTrajectory": _trajectory,
    "geometry_msgs/msg/Twist": _twist,
    "geometry_msgs/msg/TwistStamped": _twist,
    "geometry_msgs/msg/Pose": _pose,
    "geometry_msgs/msg/PoseStamped": _pose,
}


@dataclass
class Topic:
    name: str
    schema: str
    count: int


@dataclass
class Bag:
    name: str  # path relative to the input, shown in reports
    files: list[Path]  # one or more .mcap files, in recording order


@dataclass
class Conversion:
    root: Path  # the LeRobot dataset written
    bags: list[Bag]
    state_topic: str
    action_topic: str | None
    camera_topics: list[str]
    warnings: list[str] = field(default_factory=list)
    problems: list[tuple[str, str, dict]] = field(default_factory=list)  # findings: (code, message, details)
    empty: bool = False  # nothing could be read, so no dataset was written


def _readers():
    try:
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory
    except ImportError as e:  # pragma: no cover - depends on extras
        raise DatasetError("Reading ROS 2 bags needs mcap support: pip install 'robolint[ros2]'") from e
    return make_reader, DecoderFactory


def is_ros2_source(source: str | Path) -> bool:
    p = Path(source).expanduser()
    if p.is_file():
        return p.suffix.lower() == ".mcap"
    if not p.is_dir() or (p / "meta" / "info.json").exists():
        return False
    return next(p.rglob("*.mcap"), None) is not None


def find_bags(source: str | Path) -> list[Bag]:
    """The bags under `source`, one per episode, sorted by path."""
    p = Path(source).expanduser()
    if p.is_file():
        return [Bag(name=p.name, files=[p])]
    groups: dict[Path, list[Path]] = {}
    for f in sorted(p.rglob("*.mcap")):
        # rosbag2 splits long recordings into several files inside one bag folder
        key = f.parent if (f.parent / "metadata.yaml").exists() else f
        groups.setdefault(key, []).append(f)
    bags = []
    for key in sorted(groups):
        rel = key.relative_to(p) if key != p else Path(key.name)
        bags.append(Bag(name=str(rel), files=sorted(groups[key], key=_split_order)))
    return bags


def _split_order(f: Path) -> tuple[int, str]:
    m = re.search(r"_(\d+)\.mcap$", f.name)
    return (int(m.group(1)) if m else -1, f.name)


def list_topics(files: Iterable[Path], broken: dict[Path, str] | None = None) -> dict[str, Topic]:
    """The topics in `files`. Damaged files raise DatasetError, or are noted in `broken` when it is given."""
    make_reader, _ = _readers()
    topics: dict[str, Topic] = {}
    for f in files:
        with open(f, "rb") as fh:
            why = None
            try:
                summary = make_reader(fh).get_summary()
                if summary is None:
                    why = "it has no summary section (was the recording stopped cleanly?)"
            except Exception as e:
                summary, why = None, " ".join(str(e).split())[:200] or type(e).__name__
            if summary is None:
                if broken is None:
                    raise DatasetError(f"unreadable MCAP file {f.name}: {why}")
                broken[f] = str(why)
                continue
            counts = summary.statistics.channel_message_counts if summary.statistics else {}
            for cid, ch in summary.channels.items():
                sch = summary.schemas.get(ch.schema_id)
                t = topics.setdefault(ch.topic, Topic(ch.topic, sch.name if sch else "", 0))
                t.count += int(counts.get(cid, 0))
    return topics


def pick_topics(
    topics: dict[str, Topic], state_topic: str | None = None, action_topic: str | None = None
) -> tuple[str, str | None, list[str]]:
    """(state topic, action topic or None, notes). Explicit topics win. Otherwise the state is a
    JointState topic that is not named like a command (/joint_states first), and the action is the
    busiest numeric topic named like one (command, action, leader, target, joy, ...)."""
    notes: list[str] = []
    numeric = {n: t for n, t in topics.items() if t.schema in EXTRACT and t.count > 0}
    for given, what in ((state_topic, "state"), (action_topic, "action")):
        if given is not None and given not in numeric:
            have = ", ".join(f"{n} ({t.schema})" for n, t in sorted(numeric.items())) or "none"
            raise DatasetError(f"{what} topic {given!r} not found among supported topics: {have}")
    if state_topic is None:
        cands = [
            n
            for n, t in numeric.items()
            if t.schema == "sensor_msgs/msg/JointState" and not ACTION_HINT.search(n) and n != action_topic
        ]
        if not cands:
            have = ", ".join(f"{n} ({t.schema})" for n, t in sorted(topics.items())) or "none"
            raise DatasetError(f"no joint state topic found; pass --state-topic (topics: {have})")
        state_topic = min(cands, key=lambda n: (n.rstrip("/").split("/")[-1] != "joint_states", -numeric[n].count, n))
        if len(cands) > 1:
            notes.append(f"several joint state topics; using {state_topic} (choose with --state-topic)")
    if action_topic is None:
        cands = [n for n in numeric if n != state_topic and ACTION_HINT.search(n)]
        if cands:
            action_topic = max(cands, key=lambda n: (numeric[n].count, n))
            if len(cands) > 1:
                notes.append(f"several command topics; using {action_topic} (choose with --action-topic)")
        else:
            notes.append(
                "no command topic found, so actions were not checked; pass --action-topic if the commands were recorded"
            )
    return state_topic, action_topic, notes


def _stamp(msg: Any, log_time: int) -> int:
    h = getattr(msg, "header", None)
    if h is not None:
        st = h.stamp
        ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
        if ns > 0:
            return ns
    return int(log_time)


class _Series:
    """One topic's samples, with joint names kept in a fixed order across messages."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.t: list[int] = []
        self.rows: list[dict[str, float] | list[float]] = []

    def add(self, t: int, names: list[str], values: list[float]) -> None:
        self.t.append(t)
        if names and len(names) == len(values):
            for n in names:
                if n not in self.names:
                    self.names.append(n)
            self.rows.append(dict(zip(names, values, strict=True)))
        else:
            self.rows.append(values)

    def matrix(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """(time stamps, values, names), in the order the messages were recorded. Stamps that go back stay
        as they are, for the timing check to report."""
        t = np.asarray(self.t, dtype=np.int64)
        width = len(self.names) or max((len(r) for r in self.rows if isinstance(r, list)), default=0)
        out = np.full((len(self.rows), width), np.nan)
        given = np.zeros((len(self.rows), width), bool)
        for i, r in enumerate(self.rows):
            if isinstance(r, dict):
                for k, n in enumerate(self.names):
                    if n in r:
                        out[i, k], given[i, k] = r[n], True
            else:
                m = min(width, len(r))
                out[i, :m], given[i, :m] = r[:m], True
        # A joint missing from a partial message keeps its last value; a value sent as NaN stays NaN.
        for k in range(width):
            ok = given[:, k]
            if ok.any() and not ok.all():
                idx = np.where(ok, np.arange(len(ok)), 0)
                np.maximum.accumulate(idx, out=idx)
                first = int(np.argmax(ok))
                out[:, k] = np.where(np.arange(len(ok)) < first, out[first, k], out[idx, k])
        names = self.names or [f"{i}" for i in range(width)]
        return t, out, names


EXTRA = {"observation.velocity": "velocity", "observation.effort": "effort"}  # further JointState fields


def _read_bag(bag: Bag, state_topic: str, action_topic: str | None, schemas: dict[str, str]):
    make_reader, DecoderFactory = _readers()
    series = {state_topic: _Series()}
    if action_topic:
        series[action_topic] = _Series()
    topics = list(series)
    joint_state = schemas[state_topic] == "sensor_msgs/msg/JointState"
    if joint_state:
        series.update({k: _Series() for k in EXTRA})
    for f in bag.files:
        with open(f, "rb") as fh:
            reader = make_reader(fh, decoder_factories=[DecoderFactory()])
            try:
                for _schema, channel, message, decoded in reader.iter_decoded_messages(topics=topics):
                    names, values = EXTRACT[schemas[channel.topic]](decoded)
                    t = _stamp(decoded, message.log_time)
                    series[channel.topic].add(t, names, values)
                    if joint_state and channel.topic == state_topic:
                        for k, attr in EXTRA.items():
                            extra = [float(x) for x in getattr(decoded, attr)]
                            if names and len(extra) == len(names):
                                series[k].add(t, names, extra)
            except Exception as e:
                raise DatasetError(f"could not read {bag.name}: {e}") from e
    return {k: v.matrix() for k, v in series.items()}


def _same_joints(
    x: np.ndarray, have: list[str], want: list[str], topic: str, bag: str, found: list[tuple[str, str, dict]] | None
) -> np.ndarray:
    """The columns of `x` in the order of `want`. A bag with other joints than the first one is reported,
    and the joints it lacks read as missing."""
    if have == want:
        return x
    if sorted(have) == sorted(want) and len(set(have)) == len(have):  # the same joints in another order
        return x[:, [have.index(n) for n in want]]
    if found is not None:
        lack, more = [n for n in want if n not in have], [n for n in have if n not in want]
        parts = [f"lacks {', '.join(lack[:4])}" if lack else "", f"also has {', '.join(more[:4])}" if more else ""]
        found.append(
            (
                "ROBOT_MISMATCH",
                f"{bag}: {topic} has {len(have)} joints, the first bag {len(want)} ({'; '.join(p for p in parts if p)})",
                {"file": bag, "missing": lack, "extra": more},
            )
        )
    out = np.full((len(x), len(want)), np.nan)
    for k, n in enumerate(want):
        if n in have:
            out[:, k] = x[:, have.index(n)]
    return out


def _cache_root(bags: list[Bag], state_topic: str | None, action_topic: str | None) -> Path:
    h = hashlib.sha256(f"v{CONVERTER_VERSION}|{state_topic}|{action_topic}".encode())
    for b in bags:
        for f in b.files:
            st = f.stat()
            h.update(f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
    base = Path(os.environ.get("ROBOLINT_CACHE", Path.home() / ".cache" / "robolint")) / "ros2"
    return base / h.hexdigest()[:20]


def convert(
    source: str | Path,
    out: str | Path | None = None,
    *,
    state_topic: str | None = None,
    action_topic: str | None = None,
    task: str | None = None,
    fps: float | None = None,
) -> Conversion:
    """Write the bags under `source` as a LeRobot v3 dataset in `out` (default: a cache folder
    reused while the bags are unchanged) and return what was used."""
    bags = find_bags(source)
    if not bags:
        raise DatasetError(f"no .mcap files under {source}")
    broken: dict[Path, str] = {}
    topics = list_topics((f for b in bags for f in b.files), broken)
    problems = [
        (
            "DATA_FILE_UNREADABLE",
            f"{f.name} is damaged or incomplete and could not be read: {why}",
            {"file": f.name},
        )
        for f, why in broken.items()
    ]
    bags = [b for b in bags if not any(f in broken for f in b.files)]
    if not bags:
        return Conversion(Path(source), [], state_topic or "", action_topic, [], [], problems, empty=True)
    st, at, notes = pick_topics(topics, state_topic, action_topic)
    cams = sorted(n for n, t in topics.items() if t.schema in IMAGE_TYPES)
    root = Path(out) if out is not None else _cache_root(bags, state_topic, action_topic)
    done = root / "meta" / ".robolint-ros2.json"
    conv = Conversion(
        root=root, bags=bags, state_topic=st, action_topic=at, camera_topics=cams, warnings=notes, problems=problems
    )
    if cams:
        conv.warnings.append(f"camera topics {', '.join(cams)} are listed but their images are not checked yet")
    if out is None and done.exists():
        kept = json.loads(done.read_text(encoding="utf-8"))
        conv.problems.extend((c, m, d) for c, m, d in kept.get("problems", []))
        return conv
    found: list[tuple[str, str, dict]] = []  # problems inside readable bags, kept with the converted copy
    schemas = {n: t.schema for n, t in topics.items()}

    cols: dict[str, list] = {
        k: []
        for k in (
            "observation.state",
            *EXTRA,
            "action",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        )
    }
    ep_rows = []
    names: dict[str, list[str]] = {}
    periods = []
    total = 0
    for bag in bags:
        e = len(ep_rows)
        try:
            s = _read_bag(bag, st, at, schemas)
        except DatasetError as e:
            found.append(("DATA_FILE_UNREADABLE", f"{e}: damaged or incomplete", {"file": bag.name}))
            continue
        ts, state, s_names = s[st]
        if len(ts) == 0:
            conv.warnings.append(f"{bag.name} has no {st} messages and was skipped")
            continue
        names.setdefault("observation.state", s_names)
        state = _same_joints(state, s_names, names["observation.state"], st, bag.name, found)
        for k in EXTRA:
            tx, vals, x_names = s.get(k, (np.zeros(0), np.zeros((0, 0)), []))
            full = len(tx) == len(ts) and x_names == s_names
            if full and (k in names or not ep_rows):
                names.setdefault(k, names["observation.state"])
            if k in names:
                vals = (
                    _same_joints(vals, x_names, names[k], st, bag.name, None) if full else np.full_like(state, np.nan)
                )
                cols[k].extend(vals.astype(np.float32).tolist())
        if at:
            ta, act, a_names = s[at]
            names.setdefault("action", a_names)
            if len(ta) == 0:
                act_f = np.full((len(ts), len(names["action"])), np.nan)
            else:
                act = _same_joints(act, a_names, names["action"], at, bag.name, found)
                order = np.argsort(ta, kind="stable")
                ta, act = ta[order], act[order]
                # latest command at or before each state frame (the first one before any arrives)
                j = np.clip(np.searchsorted(ta, ts, side="right") - 1, 0, None)
                act_f = act[j]
            cols["action"].extend(act_f.astype(np.float32).tolist())
        n = len(ts)
        rel = (ts - ts[0]) / 1e9
        if n > 1:
            periods.append(np.median(np.diff(rel)))
        cols["observation.state"].extend(state.astype(np.float32).tolist())
        cols["timestamp"].extend(rel.astype(np.float32).tolist())
        cols["frame_index"].extend(range(n))
        cols["episode_index"].extend([e] * n)
        cols["index"].extend(range(total, total + n))
        cols["task_index"].extend([0] * n)
        ep_rows.append(
            {
                "episode_index": e,
                "tasks": [task or Path(source).expanduser().resolve().name],
                "length": n,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": total,
                "dataset_to_index": total + n,
                "source_file": bag.name,
            }
        )
        total += n
    conv.problems.extend(found)
    if not ep_rows:
        if found:
            conv.empty = True
            return conv
        raise DatasetError(f"none of the bags under {source} have {st} messages")
    if not at:
        del cols["action"]
    for k in EXTRA:
        if k not in names:
            del cols[k]
    if fps is None:
        period = float(np.median(periods)) if periods else 0.0
        fps = round(1.0 / period, 3) if period > 0 else 1.0

    root.mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    width = {k: len(v) for k, v in names.items()}
    arrays = {}
    for k, v in cols.items():
        if k in width:
            arrays[k] = pa.array(v, type=pa.list_(pa.float32(), width[k]))
        elif k == "timestamp":
            arrays[k] = pa.array(v, type=pa.float32())
        else:
            arrays[k] = pa.array(v, type=pa.int64())
    pq.write_table(pa.table(arrays), root / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist(ep_rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({"task_index": [0], "task": [ep_rows[0]["tasks"][0]]}), root / "meta" / "tasks.parquet")
    features: dict[str, Any] = {k: {"dtype": "float32", "shape": [width[k]], "names": names[k]} for k in width}
    features.update(
        {
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        }
    )
    info = {
        "codebase_version": "v3.0",
        "source_format": "ros2",
        "robot_type": None,
        "total_episodes": len(ep_rows),
        "total_frames": total,
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(ep_rows)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    done.write_text(
        json.dumps(
            {"state_topic": st, "action_topic": at, "bags": [b.name for b in bags], "problems": found}, indent=2
        ),
        encoding="utf-8",
    )
    return conv
