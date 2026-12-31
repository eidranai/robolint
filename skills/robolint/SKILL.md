---
name: robolint
description: Check a robot learning dataset (LeRobot v2 or v3, local folder or Hugging Face repo) for broken episodes before training on it. Use when someone records, downloads, merges, cleans or trains on robot demonstrations, or when a robot policy trains badly and the data may be the reason.
license: MIT
---

# robolint

robolint finds the episodes in a robot dataset that would quietly make a policy worse: robots that never
move, two recordings stored as one, clocks that run backwards, labels that don't match the data. Nothing
crashes when these are present, so check before training.

## 1. Check the dataset

```bash
pip install "robolint[all]"
robolint check ORG/DATASET --json report.json        # a Hugging Face dataset
robolint check ./my_dataset --json report.json       # a local folder
```

- Big dataset? Add `--max-episodes 200` for a quick look. The result then covers only those episodes, so say so.
- Add `--videos` to check the camera files too. It downloads every video, so ask first if the dataset is large.
- Add `--html report.html` for a report a person can open.

## 2. Read the result

`report.json` has `score` (0 to 100), `grade` (A to F), `episodes` (how many are clean, have warnings or have
errors), `issues` (each kind of problem with how many episodes it affects) and `findings` (every problem with
its `code`, `severity`, `message` and `episode`; `episode` is null when it is about the whole dataset).

- **error**: don't train on that episode as it is.
- **warning**: look at it. Often fine to keep.
- **info**: for reference.

Go by the errors, not the letter. A dataset can get a good grade and still hold a few broken episodes.

| Code | What to do |
|---|---|
| `DEAD_EPISODE`, `EPISODE_TOO_SHORT`, `STATE_FROZEN` | Leave the episode out. |
| `FRAME_INDEX_DUPLICATE` with `TIMESTAMP_NONMONOTONIC` | Two recordings are probably stored as one episode. Leave it out or split it. |
| `EPISODE_LENGTH_MISMATCH`, `EPISODE_COUNT_MISMATCH`, `FRAME_COUNT_MISMATCH` | The metadata is wrong. Rebuild it from the data before trusting any episode index. |
| `IDLE_PADDING` | Trim the waiting at the start and end. The rest of the episode is usually good. |
| `ACTION_SPIKE` | A jump in the commands. Look at it, then smooth or trim. |
| `FAILED_GRASP` | The gripper closed on nothing. Look before dropping it: it can be a false alarm. |
| `TASK_EMPTY`, `EPISODE_TASK_EMPTY`, `TASK_VAGUE` | Write a real task description if the policy follows language. |

## 3. Leave out the bad episodes

```bash
robolint check ORG/DATASET --exclude-out bad_episodes.txt   # one episode number per line
```

Or pick the good ones in Python and train on those:

```python
from robolint import lint

result = lint("ORG/DATASET")
bad = {f.episode for f in result.findings if f.episode is not None and f.severity.label == "error"}
keep = [ep.index for ep in result.dataset.episodes if ep.index not in bad]
# LeRobotDataset("ORG/DATASET", episodes=keep)
```

## 4. Keep it clean

```bash
robolint check ./my_dataset --fail-under 85    # exits with 1 when the score is lower, for CI
```

## Rules

- Never delete or change the person's data. List the episodes, say why, and let them decide.
- The score sums up the problems robolint found. It does not predict how well a policy will do.
- Some checks are judgment calls. Look at an episode before calling it bad.
- Say which episodes were checked and whether the videos were.

Made by [Eidran](https://eidran.com/robolint). Source and full docs:
[github.com/maxmccutcheon59/robolint](https://github.com/maxmccutcheon59/robolint).
