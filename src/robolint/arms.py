"""Robot arms robolint already knows (`--robot fr3`), with the limits their makers publish.

Radians, radians per second and newton metres. Sources, read December 30, 2026:
  fr3, panda     frankarobotics/franka_description, robots/{fr3,fer}/joint_limits.yaml
  ur3e/5e/10e    UniversalRobots/Universal_Robots_ROS2_Description, config/*/joint_limits.yaml. That file halves
                 the elbow's range for motion planning; here it has the +-360 degrees the maker gives every joint.
"""

from __future__ import annotations

import math

from .robot import Joint, Robot

_UR = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


def _franka(rows: list[tuple[float, float, float, float]], name: str) -> Robot:
    joints = [
        Joint(f"joint{i}", "rad", lower=lo, upper=up, max_speed=v, max_effort=t)
        for i, (lo, up, v, t) in enumerate(rows, 1)
    ]
    return Robot(tuple(joints), source=name, unit_known=False, arm=True)


def _ur(speeds: tuple[int, ...], torques: tuple[int, ...], name: str, free_wrist: bool = False) -> Robot:
    joints = []
    for i, (n, v, t) in enumerate(zip(_UR, speeds, torques, strict=True)):
        turn = None if free_wrist and i == 5 else 2 * math.pi
        joints.append(
            Joint(
                n,
                "rad",
                lower=None if turn is None else -turn,
                upper=turn,
                max_speed=math.radians(v),
                max_effort=float(t),
            )
        )
    return Robot(tuple(joints), source=name, unit_known=False, arm=True)


ARMS: dict[str, Robot] = {
    "fr3": _franka(
        [
            (-2.9007, 2.9007, 2.62, 87.0),
            (-1.8361, 1.8361, 2.62, 87.0),
            (-2.9007, 2.9007, 2.62, 87.0),
            (-3.077, -0.1169, 2.62, 87.0),
            (-2.8763, 2.8763, 5.26, 12.0),
            (0.4398, 4.6216, 4.18, 12.0),
            (-3.0508, 3.0508, 5.26, 12.0),
        ],
        "fr3",
    ),
    "panda": _franka(
        [
            (-2.8973, 2.8973, 2.175, 87.0),
            (-1.7628, 1.7628, 2.175, 87.0),
            (-2.8973, 2.8973, 2.175, 87.0),
            (-3.0718, -0.0698, 2.175, 87.0),
            (-2.8973, 2.8973, 2.61, 12.0),
            (-0.0175, 3.7525, 2.61, 12.0),
            (-2.8973, 2.8973, 2.61, 12.0),
        ],
        "panda",
    ),
    "ur3e": _ur((180, 180, 180, 360, 360, 360), (54, 54, 28, 9, 9, 9), "ur3e", free_wrist=True),
    "ur5e": _ur((180, 180, 180, 180, 180, 180), (150, 150, 150, 28, 28, 28), "ur5e"),
    "ur10e": _ur((120, 120, 180, 180, 180, 180), (330, 330, 150, 54, 54, 54), "ur10e"),
}
ALIASES = {"franka": "panda", "fer": "panda", "franka_panda": "panda", "franka_fr3": "fr3", "droid": "panda"}


def known(name: str) -> Robot | None:
    key = name.strip().lower().replace("-", "_")
    return ARMS.get(ALIASES.get(key, key))
