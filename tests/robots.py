"""A small robot arm recorded six times, for tests of the sensor and limit checks.

Six joints (radians) and a gripper follow their commands two frames late with a little sensor noise.
`change` gets the list of episodes (dicts of column -> array) and edits them before they are written."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 30
JOINTS = [f"joint_{i}.pos" for i in range(1, 7)]
NAMES = [*JOINTS, "gripper.pos"]
LOWER = np.array([-2.0, -1.5, -0.2, -1.8, -1.6, -2.6])
UPPER = np.array([1.6, 1.2, 2.4, 1.9, 1.7, 2.2])


def _path(rng: np.random.Generator, n: int, lo: float, hi: float) -> np.ndarray:
    """Smooth moves between random places, never quite reaching the limits."""
    stops = np.concatenate([[0.3 * (lo + hi)], rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), 5)])
    at = np.linspace(0, n - 1, len(stops))
    t = np.arange(n)
    k = np.clip(np.searchsorted(at, t, side="right") - 1, 0, len(stops) - 2)
    u = (t - at[k]) / (at[k + 1] - at[k])
    return stops[k] + (stops[k + 1] - stops[k]) * (10 * u**3 - 15 * u**4 + 6 * u**5)


def episodes(n_eps: int = 6, length: int = 240, speeds: bool = False, efforts: bool = False) -> list[dict]:
    out, total = [], 0
    for e in range(n_eps):
        rng = np.random.default_rng(100 + e)
        n = length + 7 * e
        cmd = np.stack([_path(rng, n, a, b) for a, b in zip(LOWER, UPPER, strict=True)], axis=1)
        grip = (np.sin(np.linspace(0, 9, n) + e) > 0).astype(float) * 0.8
        grip = np.convolve(np.pad(grip, 5, mode="edge"), np.ones(11) / 11, mode="valid")
        action = np.column_stack([cmd, grip])
        state = np.concatenate([np.repeat(action[:1], 2, axis=0), action[:-2]]) + rng.normal(0, 3e-4, action.shape)
        ep = {
            "observation.state": state,
            "action": action,
            "timestamp": np.arange(n) / FPS,
            "frame_index": np.arange(n),
            "episode_index": np.full(n, e),
            "index": np.arange(total, total + n),
            "task_index": np.zeros(n, int),
        }
        if speeds:
            ep["observation.velocity"] = np.gradient(state, axis=0) * FPS
        if efforts:
            ep["observation.effort"] = 4.0 * np.sin(state) + rng.normal(0, 0.05, state.shape)
        total += n
        out.append(ep)
    return out


def write(root: Path, eps: list[dict], *, names: list[str] | None = None, fps: float = FPS) -> Path:
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    cols: dict[str, pa.Array] = {}
    feats: dict[str, dict] = {}
    for k in eps[0]:
        rows = [r for ep in eps for r in np.asarray(ep[k]).tolist()]
        two = np.asarray(eps[0][k]).ndim == 2
        cols[k] = pa.array(rows, pa.list_(pa.float32()) if two else pa.float32() if k == "timestamp" else pa.int64())
        w = np.asarray(eps[0][k]).shape[1] if two else 1
        feats[k] = {"dtype": "float32", "shape": [w], "names": (names or NAMES)[:w] if two else None}
    pq.write_table(pa.table(cols), root / "data" / "chunk-000" / "file-000.parquet")
    lengths = [len(ep["index"]) for ep in eps]
    ends = np.cumsum(lengths)
    pq.write_table(
        pa.table(
            {
                "episode_index": list(range(len(eps))),
                "tasks": [["pick up the block and place it in the bin"]] * len(eps),
                "length": lengths,
                "dataset_from_index": [0, *ends[:-1].tolist()],
                "dataset_to_index": ends.tolist(),
                "data/chunk_index": [0] * len(eps),
                "data/file_index": [0] * len(eps),
            }
        ),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.table({"task_index": [0], "task": ["pick up the block and place it in the bin"]}),
        root / "meta" / "tasks.parquet",
    )
    info = {
        "codebase_version": "v3.0",
        "robot_type": "test_arm",
        "fps": fps,
        "total_episodes": len(eps),
        "total_frames": int(ends[-1]),
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": feats,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    return root


def make(root: Path, change: Callable[[list[dict]], None] | None = None, *, names=None, fps: float = FPS, **kw) -> Path:
    eps = episodes(**kw)
    if change is not None:
        change(eps)
    return write(root, eps, names=names, fps=fps)


def robot_file(path: Path, unit: str = "rad", **extra) -> Path:
    """What the arm can do: limits a little outside where it goes, and 1.25 times its top speed."""
    k = 1.0 if unit == "rad" else 180.0 / np.pi
    joints = [
        {
            "name": n,
            "unit": unit,
            "lower": float(a * k),
            "upper": float(b * k),
            "max_speed": float(4.5 * k),
            "max_effort": 5.0,
        }
        for n, a, b in zip(JOINTS, LOWER, UPPER, strict=True)
    ]
    joints.append({"name": "gripper.pos", "lower": -0.05, "upper": 0.9})
    path.write_text(json.dumps({"fps": FPS, "joints": joints, **extra}))
    return path
