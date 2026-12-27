"""The sensor checks: every problem is found where it was put, for the right reason, and nowhere else."""

import numpy as np
import pytest

from robolint import Severity, lint

from .robots import FPS, JOINTS, make

STATE, ACTION = "observation.state", "action"


def told(root, **kw):
    return [(f.code, f.episode) for f in lint(root, **kw).findings if f.severity >= Severity.WARNING]


def test_a_sound_recording_raises_nothing(tmp_path):
    assert told(make(tmp_path / "ds", speeds=True, efforts=True)) == []


def frozen(eps):
    eps[2][STATE][60:110, 1] = eps[2][STATE][60, 1]


def frozen_to_the_end(eps):
    eps[2][STATE][120:, 3] = eps[2][STATE][120, 3]


def all_frozen(eps):
    eps[2][STATE][60:110] = eps[2][STATE][60]


def zero_to_the_end(eps):
    eps[2][STATE][150:, 2] = 0.0


def one_zero(eps):
    t = int(np.argmax(np.abs(eps[2][STATE][:, 4])))
    eps[2][STATE][t, 4] = 0.0


def old_values(eps):
    eps[2][STATE][100:115] = eps[2][STATE][85:100].copy()


def full_turn(eps):
    eps[2][STATE][130:, 5] += 2 * np.pi


def jump(eps):
    eps[2][STATE][90:, 0] += 0.7


def flipped(eps):
    eps[2][STATE][:, 1] *= -1


def shifted(eps):
    eps[2][STATE][:, 1] += 0.3


def swapped(eps):
    eps[2][STATE][:, [0, 3]] = eps[2][STATE][:, [3, 0]]


def swapped_halfway(eps):
    eps[2][STATE][125:, [0, 3]] = eps[2][STATE][125:, [3, 0]]


def degrees(eps):
    eps[2][STATE][:, :6] *= 180 / np.pi


def other_robot(eps):
    s = eps[2][STATE]
    s[:, :6] = -s[:, [3, 5, 0, 1, 2, 4]] + np.array([1.0, -0.8, 0.6, 0.9, -1.1, 0.7])


@pytest.mark.parametrize(
    "change, code",
    [
        (frozen, "JOINT_FROZEN"),
        (frozen_to_the_end, "JOINT_FROZEN"),
        (all_frozen, "JOINT_FROZEN"),
        (zero_to_the_end, "SENSOR_DROPOUT"),
        (one_zero, "SENSOR_DROPOUT"),
        (old_values, "REPEATED_ROWS"),
        (full_turn, "ANGLE_WRAP"),
        (jump, "STATE_JUMP"),
        (flipped, "JOINT_SIGN_FLIPPED"),
        (shifted, "JOINT_OFFSET"),
        (swapped, "JOINTS_SWAPPED"),
        (swapped_halfway, "JOINTS_SWAPPED"),
        (degrees, "UNIT_MISMATCH"),
        (other_robot, "ROBOT_MISMATCH"),
    ],
)
def test_found_only_in_the_recording_that_has_it(tmp_path, change, code):
    got = told(make(tmp_path / "ds", change))
    assert (code, 2) in got, got
    assert {ep for _, ep in got} == {2}


def every(f):
    def change(eps):
        for ep in eps:
            f(ep)

    return change


def dead(ep):
    ep[STATE][:, 2] = 0.4


def copied(ep):
    ep[STATE][:] = ep[ACTION]


def copied_one_row_later(ep):
    ep[STATE][1:] = ep[ACTION][:-1]


def one_joint_copied(ep):
    ep[STATE][:, 4] = ep[ACTION][:, 4]


def direction(ep):
    v = ep[STATE][:, :3] + np.array([0.0, 0.0, 3.0])
    ep[STATE][:, :3] = v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize(
    "f, code, joints",
    [
        (dead, "JOINT_DEAD", ["joint_3.pos"]),
        (copied, "STATE_COPIES_ACTION", None),
        (copied_one_row_later, "STATE_COPIES_ACTION", None),
        (one_joint_copied, "STATE_COPIES_ACTION", ["joint_5.pos"]),
        (direction, "NOT_JOINT_ANGLES", JOINTS[:3]),
    ],
)
def test_problems_of_the_whole_dataset(tmp_path, f, code, joints):
    r = lint(make(tmp_path / "ds", every(f)))
    hits = [x for x in r.findings if x.code == code and x.episode is None]
    assert len(hits) == 1, [(x.code, x.episode) for x in r.findings]
    if joints is not None:
        assert hits[0].details["joints"] == joints


def test_an_arm_that_stops_with_its_command_or_starts_late_is_not_frozen(tmp_path):
    def change(eps):
        for k in (ACTION, STATE):  # the operator pauses, and the readings are steady to the last digit
            x = eps[1][k]
            eps[1][k] = np.concatenate([x[:80], np.repeat(x[80:81], 60, axis=0), x[80:-60]])
        eps[3][STATE][60:] = eps[3][ACTION][56:-4]  # a slower answer than usual

    assert not [c for c in told(make(tmp_path / "ds", change)) if c[0] == "JOINT_FROZEN"]


def test_a_blocked_gripper_and_an_arm_that_sags_are_sound(tmp_path):
    def change(eps):
        for ep in eps:
            ep[STATE][:, 6] = np.maximum(ep[STATE][:, 6], 0.35)  # an object keeps the gripper open
            ep[STATE][:, 1] += 0.08  # gravity: 4.6 degrees, the same in every recording

    assert told(make(tmp_path / "ds", change)) == []


def test_a_change_of_sign_of_a_rotation_is_a_note_not_a_jump(tmp_path):
    names = ["x", "y", "z", "qx", "qy", "qz", "qw"]

    def change(eps):
        for ep in eps:
            a = ep[STATE][:, 0] / 2
            q = np.column_stack([np.sin(a), np.zeros((len(a), 2)), np.cos(a)])
            q[100:] *= -1
            ep[STATE][:, 3:] = q

    r = lint(make(tmp_path / "ds", change, names=names))
    flips = [f for f in r.findings if f.code == "ROTATION_WRAP"]
    assert len(flips) == 6 and all(f.severity == Severity.INFO for f in flips)
    assert not [f for f in r.findings if f.code == "STATE_JUMP"]


def test_a_rotation_written_another_way_is_a_note_not_a_jump(tmp_path):
    names = ["ee.x", "ee.y", "ee.z", "ee.rx", "ee.ry", "ee.rz", "gripper.pos"]

    def change(eps):
        for ep in eps:
            n = len(ep["index"])
            axis = np.array([0.6, 0.0, 0.8])
            angle = np.linspace(2.0, 4.2, n)  # passes half a turn, where a rotation vector turns to its other side
            angle = np.where(angle > np.pi, angle - 2 * np.pi, angle)
            ep[STATE][:, 3:6] = angle[:, None] * axis

    r = lint(make(tmp_path / "ds", change, names=names))
    notes = [f for f in r.findings if f.code == "ROTATION_WRAP"]
    assert len(notes) == 6 and all(f.severity == Severity.INFO for f in notes)
    assert not [f for f in r.findings if f.code in ("STATE_JUMP", "ANGLE_WRAP")]


@pytest.mark.parametrize("what, text", [("zero", "always 0"), ("degrees", "degrees against radians")])
def test_stored_speeds_must_fit_the_motion(tmp_path, what, text):
    def change(eps):
        for ep in eps:
            if what == "zero":
                ep["observation.velocity"][:, 3] = 0.0
            else:
                ep["observation.velocity"][:] *= 180 / np.pi

    hits = [f for f in lint(make(tmp_path / "ds", change, speeds=True)).findings if f.code == "SPEED_MISMATCH"]
    assert len(hits) == 1 and text in hits[0].message, [f.message for f in hits]


@pytest.mark.parametrize("fps, found", [(FPS, False), (FPS * 1.004, True), (FPS * 0.97, True)])
def test_a_rate_that_is_a_little_off_shows_in_even_timestamps(tmp_path, fps, found):
    assert (("TIMESTAMP_DRIFT", 0) in told(make(tmp_path / "ds", fps=fps))) is found
