"""The recording against the robot file (--robot): limits, units, names and frame rate."""

import json

import numpy as np
import pytest

from robolint import Severity, lint
from robolint.cli import main
from robolint.dataset import DatasetError
from robolint.robot import load_robot

from .robots import FPS, JOINTS, LOWER, UPPER, make, robot_file

STATE = "observation.state"


def told(r):
    return [(f.code, f.episode) for f in r.findings if f.severity >= Severity.WARNING]


@pytest.mark.parametrize("unit", ["rad", "deg"])
def test_a_sound_recording_stays_within_its_limits(tmp_path, unit):
    def change(eps):
        for ep in eps:
            if unit == "deg":
                for k in (STATE, "action", "observation.velocity"):
                    ep[k][:, :6] *= 180 / np.pi

    root = make(tmp_path / "ds", change, speeds=True, efforts=True)
    r = lint(root, robot=robot_file(tmp_path / "robot.json", unit))
    assert told(r) == []


def bump(j, to):
    def change(eps):
        x = eps[2][STATE][:, j]
        w = np.sin(np.linspace(0, np.pi, 41))
        x[100:141] += (to - x[100:141]) * w

    return change


def fast(eps):
    eps[2][STATE][100:, 0] += np.concatenate([[0.2, 0.4, 0.2], np.zeros(len(eps[2]["index"]) - 103)])


def strong(eps):
    eps[2]["observation.effort"][90:93, 1] = 5.2


def pinned(eps):
    eps[2][STATE][100:130, 3] = UPPER[3]


@pytest.mark.parametrize(
    "change, code, joint",
    [
        (bump(1, UPPER[1] + 0.02), "POSITION_LIMIT", JOINTS[1]),
        (bump(4, LOWER[4] - 1.0), "POSITION_LIMIT", JOINTS[4]),
        (fast, "SPEED_LIMIT", JOINTS[0]),
        (strong, "EFFORT_LIMIT", JOINTS[1]),
        (pinned, "POSITION_LIMIT_REACHED", JOINTS[3]),
    ],
)
def test_a_broken_limit_names_the_joint(tmp_path, change, code, joint):
    r = lint(make(tmp_path / "ds", change, efforts=True), robot=robot_file(tmp_path / "robot.json"))
    hits = [f for f in r.findings if f.code == code]
    assert [f.episode for f in hits] == [2] and joint in hits[0].details["joints"], told(r)


def test_without_a_robot_file_no_limit_is_judged(tmp_path):
    codes = {f.code for f in lint(make(tmp_path / "ds", bump(1, UPPER[1] + 0.02))).findings}
    assert not codes & {"POSITION_LIMIT", "SPEED_LIMIT", "EFFORT_LIMIT", "LIMITS_NOT_CHECKED"}


@pytest.mark.parametrize("says, is_, factor", [("deg", "radians", 1.0), ("rad", "degrees", 180 / np.pi)])
def test_the_wrong_unit_is_said_once_for_the_dataset(tmp_path, says, is_, factor):
    def change(eps):
        for ep in eps:
            ep[STATE][:, :6] *= factor
            ep["action"][:, :6] *= factor

    r = lint(make(tmp_path / "ds", change), robot=robot_file(tmp_path / "robot.json", says))
    hits = [f for f in r.findings if f.code == "UNIT_MISMATCH"]
    assert len(hits) == 1 and hits[0].episode is None and is_ in hits[0].message, [f.message for f in r.findings]
    assert not [c for c, _ in told(r) if c == "POSITION_LIMIT"]


@pytest.mark.parametrize("factor", [1000.0, 0.001])
def test_efforts_in_another_unit(tmp_path, factor):
    def change(eps):
        for ep in eps:
            ep["observation.effort"] *= factor

    r = lint(make(tmp_path / "ds", change, efforts=True), robot=robot_file(tmp_path / "robot.json"))
    assert ("UNIT_MISMATCH", None) in told(r)


def test_frame_rate_and_names_are_compared(tmp_path):
    root = make(tmp_path / "ds")
    path = robot_file(tmp_path / "robot.json", fps=FPS * 2)
    d = json.loads(path.read_text())
    d["joints"].append({"name": "joint_7.pos", "lower": -1, "upper": 1})
    path.write_text(json.dumps(d))
    got = told(lint(root, robot=path))
    assert ("FPS_MISMATCH", None) in got and ("ROBOT_FILE_MISMATCH", None) in got


def test_joints_without_limits_are_named_as_not_checked(tmp_path):
    path = robot_file(tmp_path / "robot.json")
    d = json.loads(path.read_text())
    d["joints"] = d["joints"][:5]
    path.write_text(json.dumps(d))
    r = lint(make(tmp_path / "ds"), robot=path)
    note = [f for f in r.findings if f.code == "LIMITS_NOT_CHECKED"]
    assert len(note) == 1 and note[0].severity == Severity.INFO
    assert note[0].details["dims"] == ["joint_6.pos", "gripper.pos"] and told(r) == []


URDF = """<?xml version="1.0"?>
<robot name="arm">
  <joint name="base_fixed" type="fixed"/>
  {joints}
  <joint name="gripper" type="prismatic"><limit lower="0" upper="0.9" effort="20" velocity="0"/></joint>
</robot>"""


@pytest.mark.parametrize("unit", ["rad", "deg"])
def test_a_urdf_works_for_recordings_in_radians_and_degrees(tmp_path, unit):
    k = 180 / np.pi if unit == "deg" else 1.0

    def change(eps):
        bump(1, UPPER[1] + 0.2)(eps)
        for ep in eps:
            ep[STATE][:, :6] *= k
            ep["action"][:, :6] *= k

    rows = "\n  ".join(
        f'<joint name="{n[:-4]}" type="revolute"><limit lower="{a}" upper="{b}" effort="5" velocity="4.5"/></joint>'
        for n, a, b in zip(JOINTS, LOWER, UPPER, strict=True)
    )
    path = tmp_path / "arm.urdf"
    path.write_text(URDF.format(joints=rows))
    assert [j.name for j in load_robot(path).joints] == [n[:-4] for n in JOINTS] + ["gripper"]
    got = told(lint(make(tmp_path / "ds", change), robot=path))
    assert ("POSITION_LIMIT", 2) in got and {ep for c, ep in got if c == "POSITION_LIMIT"} == {2}, got


@pytest.mark.parametrize(
    "text, why",
    [
        ("{", "not valid JSON"),
        ('{"joints": [{"lower": 1}]}', "needs a name"),
        ('{"joints": [{"name": "a", "unit": "bananas"}]}', "unknown unit"),
        ('{"joints": [{"name": "a", "lower": 2, "upper": 1}]}', "not below"),
        ('{"joints": [{"name": "a", "lower": "x"}]}', "must be a number"),
        ('<!DOCTYPE r [<!ENTITY a "b">]><robot/>', "XML entities"),
        ("<robot", "not valid XML"),
        ("<robot/>", "no movable joints"),
    ],
)
def test_a_bad_robot_file_is_explained(tmp_path, text, why, capsys):
    p = tmp_path / "robot.file"
    p.write_text(text)
    with pytest.raises(DatasetError, match=why):
        load_robot(p)
    assert main(["check", str(make(tmp_path / "ds")), "--robot", str(p)]) == 2
    assert why in capsys.readouterr().err


def test_the_command_line_takes_the_robot_file(tmp_path):
    root, out = make(tmp_path / "ds", bump(4, LOWER[4] - 1.0)), tmp_path / "r.json"
    assert main(["check", str(root), "--robot", str(robot_file(tmp_path / "robot.json")), "--json", str(out)]) == 0
    assert any(f["code"] == "POSITION_LIMIT" and f["episode"] == 2 for f in json.loads(out.read_text())["findings"])


def test_a_recording_that_runs_at_another_rate_is_named(tmp_path):
    def slow(eps):
        eps[2]["timestamp"] = eps[2]["timestamp"] * 1.2

    r = lint(make(tmp_path / "ds", slow), robot=robot_file(tmp_path / "robot.json"))
    hits = [f for f in r.findings if f.code == "FPS_MISMATCH"]
    assert [f.episode for f in hits] == [2] and hits[0].details["recorded"] == pytest.approx(25, rel=0.01)


def test_time_stamps_in_another_unit_show_against_the_robot_file(tmp_path):
    def milliseconds(eps):
        for ep in eps:
            ep["timestamp"] = ep["timestamp"] * 1000

    root = make(tmp_path / "ds", milliseconds, fps=FPS / 1000)  # a converter worked the rate out from the stamps
    assert told(lint(root)) == []  # nothing contradicts them...
    assert ("FPS_MISMATCH", None) in told(lint(root, robot=robot_file(tmp_path / "robot.json")))


def test_a_clock_that_wobbles_is_sound(tmp_path):
    def wobble(eps):
        for k, ep in enumerate(eps):
            rng = np.random.default_rng(k)
            n = len(ep["index"])
            steps = (1 + 0.06 * np.sin(np.arange(n - 1) / 17 + k) + rng.normal(0, 0.03, n - 1)) / FPS
            ep["timestamp"] = np.concatenate([[0.0], np.cumsum(steps)])

    assert told(lint(make(tmp_path / "ds", wobble), robot=robot_file(tmp_path / "robot.json"))) == []


def test_a_fast_move_below_the_speed_limit_is_sound(tmp_path):
    def quick(eps):
        for key in (STATE, "action"):
            x = eps[2][key][:, 0]
            x[60:] += np.where(np.arange(len(x) - 60) < 9, 0.1, 0.0)  # out in one frame and back: 3 of 4.5 rad/s

    root = make(tmp_path / "ds", quick)
    assert told(lint(root, robot=robot_file(tmp_path / "robot.json"))) == []


def test_numbered_joints_describe_a_state_without_names(tmp_path):
    """joint_0, joint_1, ... name the dimensions of a recording that names none, even when the state holds more."""
    from robolint.robot import Joint, Robot

    robot = Robot(joints=tuple(Joint(f"joint_{i}") for i in range(6)))
    assert robot.match([], 14) == [0, 1, 2, 3, 4, 5]
    assert Robot(joints=(Joint("joint_3"), Joint("joint_1"))).match([], 7) == [3, 1]
    assert Robot(joints=(Joint("joint_1"), Joint("joint_2"))).match([], 2) == [0, 1]  # counted from 1
    assert Robot(joints=(Joint("joint_9"),)).match([], 7) == [None]
    assert robot.match([f"joint_{i}" for i in (5, 4, 3, 2, 1, 0)], 6) == [5, 4, 3, 2, 1, 0]
