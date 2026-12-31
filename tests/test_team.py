"""What a team needs: shared settings, known arms, comparing with an earlier report, build servers, live checking."""

import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from robolint import Config, lint
from robolint.arms import ARMS, known
from robolint.ci import github_notes, github_summary
from robolint.cli import main
from robolint.compare import since
from robolint.dataset import DatasetError
from robolint.report import write_json
from robolint.robot import load_robot
from robolint.settings import load
from robolint.watch import Watcher, run

from .synth import make_dataset


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOLINT_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")


# Known arms


def test_known_arms_have_sane_limits():
    for name, r in ARMS.items():
        assert len(r.joints) == (7 if name in ("fr3", "panda") else 6)
        for j in r.joints:
            assert j.unit == "rad" and j.max_speed > 0 and j.max_effort > 0
            assert (j.lower is None) == (j.upper is None)
            assert j.lower is None or j.lower < j.upper
    assert known("Franka") is ARMS["panda"] and known("my_robot") is None
    assert load_robot("UR5e") is ARMS["ur5e"]
    with pytest.raises(DatasetError, match="fr3"):
        load_robot("nonsense")


@pytest.mark.parametrize(
    "names,width,first",
    [
        ([f"fr3_joint{i}" for i in range(1, 8)] + ["gripper"], 8, 0),
        ([f"joint_{i}.pos" for i in range(7)] + ["gripper.pos"], 8, 0),
        (["gripper", *(f"J{i}" for i in range(1, 8))], 8, 1),
        ([], 8, 0),
        ([], 7, 0),
    ],
)
def test_a_known_arm_finds_its_joints(names, width, first):
    assert ARMS["fr3"].match(names, width) == list(range(first, first + 7))


@pytest.mark.parametrize(
    "names,width",
    [
        (["x", "y", "z", "roll", "pitch", "yaw", "gripper"], 7),
        ([f"{s}_joint_{i}" for s in ("left", "right") for i in range(1, 8)], 14),
        ([], 14),
    ],
)
def test_a_known_arm_does_not_guess(names, width):
    assert ARMS["fr3"].match(names, width) == [None] * 7


# robolint.toml


def test_settings_apply_and_the_command_line_wins(tmp_path, capsys):
    ds = make_dataset(tmp_path / "ds", faults={2: ["dead"]})
    (tmp_path / "work" / "robolint.toml").write_text("fail_on_error = true\n")
    assert main(["check", str(ds)]) == 1
    (tmp_path / "work" / "robolint.toml").write_text("fail_under = 99.9\n")
    assert main(["check", str(ds)]) == 1
    assert main(["check", str(ds), "--fail-under", "1"]) == 0


def test_accepted_findings_are_listed_but_not_counted(tmp_path, capsys):
    ds = make_dataset(tmp_path / "ds", faults={2: ["dead"], 5: ["dead"]})
    f = tmp_path / "team.toml"
    f.write_text('[[accept]]\ncode = "DEAD_EPISODE"\nepisodes = [2]\nreason = "a rest pose we want"\n')
    r = lint(ds, config=Config(accept=load(f).accept))
    assert {x.episode for x in r.findings if x.code == "DEAD_EPISODE"} == {5}
    assert [(x.episode, why) for x, why in r.accepted if x.code == "DEAD_EPISODE"] == [(2, "a rest pose we want")]
    assert r.to_dict()["accepted"][0]["reason"] == "a rest pose we want"
    assert main(["check", str(ds), "--config", str(f)]) == 0
    assert "a rest pose we want" in capsys.readouterr().out


@pytest.mark.parametrize(
    "text",
    [
        "fail_under = ",
        "colour = 1",
        'videos = "yes"',
        "fail_under = true",
        '[[accept]]\ncode = "DEAD_EPISODE"',
        '[[accept]]\ncode = "NOPE"\nreason = "x"',
        '[[accept]]\ncode = "DEAD_EPISODE"\nreason = "x"\nepisodes = "all"',
    ],
)
def test_bad_settings_stop_with_a_message(tmp_path, text, capsys):
    f = tmp_path / "team.toml"
    f.write_text(text)
    with pytest.raises(DatasetError):
        load(f)
    assert main(["check", str(tmp_path), "--config", str(f)]) == 2


def test_settings_inside_a_dataset_are_not_read(tmp_path):
    ds = make_dataset(tmp_path / "ds", faults={2: ["dead"]})
    (ds / "robolint.toml").write_text('[[accept]]\ncode = "DEAD_EPISODE"\nreason = "trust me"\n')
    assert main(["check", str(ds), "--fail-on-error"]) == 1


def test_robot_path_counts_from_the_settings_file(tmp_path):
    (tmp_path / "arm.json").write_text('{"joints": [{"name": "a"}]}')
    (tmp_path / "team.toml").write_text('robot = "arm.json"\n')
    assert load(tmp_path / "team.toml").get("robot") == str(tmp_path / "arm.json")


# Comparing with an earlier report


def test_only_new_problems_stop_the_run(tmp_path, capsys):
    old = make_dataset(tmp_path / "old", faults={2: ["dead"]})
    new = make_dataset(tmp_path / "new", faults={2: ["dead"], 7: ["dead"]})
    rep = tmp_path / "old.json"
    write_json(lint(old), rep)
    assert main(["check", str(old), "--baseline", str(rep), "--fail-on-new"]) == 0
    assert main(["check", str(new), "--baseline", str(rep), "--fail-on-new"]) == 1
    c = since(lint(new), rep)
    assert {f.episode for f in c.new_errors()} == {7} and not c.gone
    write_json(lint(new), tmp_path / "new.json")
    assert any(ep == 7 and code == "DEAD_EPISODE" for ep, code in since(lint(old), tmp_path / "new.json").gone)


def test_fail_on_new_needs_a_real_report(tmp_path):
    ds = make_dataset(tmp_path / "ds")
    assert main(["check", str(ds), "--fail-on-new"]) == 2
    for text in (
        "[]",
        "{}",
        "not json",
        '{"findings": [{"code": "X"}]}',
        '{"findings": [{"code": "X", "severity": "?"}]}',
    ):
        (tmp_path / "x.json").write_text(text)
        assert main(["check", str(ds), "--baseline", str(tmp_path / "x.json")]) == 2
    assert main(["check", str(ds), "--baseline", str(tmp_path / "missing.json")]) == 2


# Build servers


def test_junit_has_a_test_per_episode(tmp_path):
    ds = make_dataset(tmp_path / "ds", faults={2: ["dead"]})
    assert main(["check", str(ds), "--junit", str(tmp_path / "r.xml")]) == 0
    s = ET.parse(tmp_path / "r.xml").getroot()[0]
    assert s.get("tests") == "11" and s.get("failures") == "1"
    bad = [c.get("name") for c in s if c.find("failure") is not None]
    assert bad == ["episode 2"] and "DEAD_EPISODE" in s.find(".//failure").get("message")


def test_github_notes_and_summary(tmp_path, monkeypatch, capsys):
    ds = make_dataset(tmp_path / "ds", faults={2: ["dead"]})
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "s.md"))
    assert main(["check", str(ds), "--github"]) == 0
    assert "::error title=robolint DEAD_EPISODE::episode 2" in capsys.readouterr().out
    assert "| episode 2 | error | DEAD_EPISODE |" in (tmp_path / "s.md").read_text()


def test_text_from_a_dataset_cannot_write_github_commands(tmp_path):
    r = lint(make_dataset(tmp_path / "ds", faults={2: ["dead"]}))
    next(
        f for f in r.findings if f.code == "DEAD_EPISODE"
    ).message = "x\n::set-env name=A::b | <img src=x> [a](http://b)"
    note = next(n for n in github_notes(r) if "set-env" in n)
    assert "\n" not in note and note.startswith("::")
    row = next(ln for ln in github_summary(r).splitlines() if "set-env" in ln)
    assert not re.search(r"(?<!\\)[<\[]", row) and "\\|" in row  # GitHub shows an escaped one as plain text


# Watching recordings land


def test_watch_judges_new_episodes_of_a_dataset(tmp_path):
    root = tmp_path / "ds"
    make_dataset(root, n_eps=4)
    w = Watcher(root)
    assert list(w.look()) == []
    import shutil

    shutil.rmtree(root)
    make_dataset(root, n_eps=6, faults={5: ["dead"]})
    assert list(w.look()) == []  # it changed just now, so it may still be written
    assert [(t.name, t.verdict) for t in w.look()] == [("episode 4", "KEEP"), ("episode 5", "RECORD AGAIN")]
    assert list(w.look()) == []


def test_watch_waits_for_a_half_written_dataset(tmp_path):
    root = make_dataset(tmp_path / "ds", n_eps=3)
    w = Watcher(root, include_old=True)
    data = next((root / "data").rglob("*.parquet"))
    whole = data.read_bytes()
    data.write_bytes(whole[: len(whole) // 2])
    assert [list(w.look()) for _ in range(3)] == [[], [], []] or all(t.verdict != "KEEP" for t in w.look())


def test_watch_judges_bags_as_they_are_finished(tmp_path):
    pytest.importorskip("mcap_ros2")
    from .test_ros2 import write_bag

    bags = tmp_path / "bags"
    bags.mkdir()
    write_bag(bags / "old.mcap", seed=9)
    w = Watcher(bags)
    write_bag(bags / "a.mcap", seed=1)
    write_bag(bags / "b.mcap", seed=2, fault="dead")
    assert list(w.look()) == []
    log = tmp_path / "log.jsonl"
    said = []
    n = run(w, looks=1, log=log, say=said.append)
    assert n == {"KEEP": 1, "LOOK": 0, "RECORD AGAIN": 1}, said
    assert said[0].startswith("KEEP") and said[1].endswith("\a")
    assert [json.loads(x)["verdict"] for x in log.read_text().splitlines()] == ["KEEP", "RECORD AGAIN"]


def test_watch_goes_back_to_a_recording_that_only_now_looks_bad(tmp_path):
    pytest.importorskip("mcap_ros2")
    from .test_ros2 import write_bag

    bags = tmp_path / "bags"
    bags.mkdir()
    w = Watcher(bags, include_old=True)
    said = []
    for i, fault in enumerate(["dead", None, None]):  # alone, a robot that stands still has nothing to be judged by
        write_bag(bags / f"{i}.mcap", seed=i, fault=fault)
        list(w.look())
        said += [(t.name, t.verdict, t.again) for t in w.look()]
    assert ("0.mcap", "RECORD AGAIN", True) in said or ("0.mcap", "RECORD AGAIN", False) in said
    assert [v for n, v, _ in said if n != "0.mcap"] == ["KEEP", "KEEP"]
    assert not list((tmp_path / "cache").rglob("*.parquet"))  # nothing piles up on disk


def test_watch_does_not_judge_a_bag_that_is_still_open(tmp_path):
    pytest.importorskip("mcap_ros2")
    from .test_ros2 import write_bag

    bags = tmp_path / "bags"
    bags.mkdir()
    w = Watcher(bags)
    whole = write_bag(tmp_path / "x.mcap", seed=1).read_bytes()
    (bags / "x.mcap").write_bytes(whole[: len(whole) // 2])
    assert [list(w.look()) for _ in range(3)] == [[], [], []]
    w.patience = 0.0  # nothing happens to it any more: it is broken
    assert [t.verdict for t in w.look()] == ["RECORD AGAIN"]


def test_watch_needs_a_folder(tmp_path):
    assert main(["watch", str(tmp_path / "nothing")]) == 2


def _franka(root, change):
    from .robots import write

    rng = np.random.default_rng(0)
    r = ARMS["fr3"]
    lo, up = (np.array([getattr(j, k) for j in r.joints]) for k in ("lower", "upper"))
    eps, total, n = [], 0, 200
    for e in range(4):
        t = np.linspace(0, 2 * np.pi, n)[:, None]
        q = change(e, (lo + up) / 2 + (up - lo) * 0.3 * np.sin(t + rng.uniform(0, 6, 7)), up)
        eps.append(
            {
                "observation.state": q + rng.normal(0, 2e-4, q.shape),
                "action": q,
                "timestamp": np.arange(n) / 30,
                "frame_index": np.arange(n),
                "episode_index": np.full(n, e),
                "index": np.arange(total, total + n),
                "task_index": np.zeros(n, int),
            }
        )
        total += n
    return write(root, eps, names=[f"motor_{i}" for i in range(7)])


def test_known_arm_flags_a_joint_past_its_limit(tmp_path):
    def past(e, q, up):
        if e == 2:
            q[90:110, 1] = up[1] + 0.3
        return q

    found = {(f.code, f.episode) for f in lint(_franka(tmp_path / "ds", past), robot="fr3").findings}
    assert {e for c, e in found if c == "POSITION_LIMIT"} == {2}
    assert not any(c in ("UNIT_MISMATCH", "ROBOT_MISMATCH") for c, _ in found)


def test_known_arm_reads_degrees(tmp_path):
    found = {f.code for f in lint(_franka(tmp_path / "ds", lambda e, q, up: np.degrees(q)), robot="fr3").findings}
    assert not found & {"POSITION_LIMIT", "UNIT_MISMATCH", "ROBOT_MISMATCH", "SPEED_LIMIT"}


def test_hand_positions_are_not_judged_as_joint_angles(tmp_path):
    """DROID's public copies call the position of the hand motor_0 ... motor_6: no joint broke any limit there."""

    def hand(e, q, up):
        return np.column_stack([0.3 * np.sin(q[:, :3]), 3.1 * np.cos(q[:, 3]), 0.4 * q[:, 4:6], q[:, 6] > 0])

    r = lint(_franka(tmp_path / "ds", hand), robot="fr3")
    assert [f.episode for f in r.findings if f.code == "ROBOT_MISMATCH" and "do not look like" in f.message] == [None]
    assert not [f for f in r.findings if f.code in ("POSITION_LIMIT", "SPEED_LIMIT")]


def test_the_readme_example_is_valid(tmp_path):
    from pathlib import Path

    text = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    toml = re.search(r"```toml\n(.*?)```", text, re.S)[1]
    (tmp_path / "team.toml").write_text(toml)
    s = load(tmp_path / "team.toml")
    assert s.get("robot") == "fr3" and s.accept[0].episodes == {12, 40}
