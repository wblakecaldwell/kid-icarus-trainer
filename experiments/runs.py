"""Numbered folders for training experiments (D-024).

Every training run that makes a player gets a folder NNN-name under its
experiment's runs/ folder, numbered in one sequence across all experiments in
the order they were started: experiments/train_height/runs/001-run1,
experiments/train_screen/runs/004-overnight1, and so on. A folder holds the
settings used, the progress, the model, and a copy of the experiment's code as
it was when the run began, so the player can be played again later. Run
folders are never deleted or renumbered. Git ignores runs/, so they exist only
on this Mac.
"""

import re
import shutil
import subprocess
from pathlib import Path

EXPERIMENTS = Path(__file__).parent
NAME = re.compile(r"^(\d{3})-(.+)$")


def all_runs():
    """Every numbered run folder, in order, as (number, folder)."""
    found = []
    for folder in EXPERIMENTS.glob("*/runs/*"):
        match = NAME.match(folder.name)
        if folder.is_dir() and match:
            found.append((int(match.group(1)), folder))
    return sorted(found)


def find_run(wanted):
    """The folder of a run, given its number ("6" or "006"), its full name, or the name without the number."""
    matches = [folder for number, folder in all_runs()
               if wanted in (folder.name, NAME.match(folder.name).group(2))
               or (wanted.isdigit() and int(wanted) == number)]
    if len(matches) != 1:
        known = ", ".join(folder.name for _, folder in all_runs())
        raise SystemExit(f"{len(matches)} runs match '{wanted}'. The runs are: {known}")
    return matches[0]


def new_run(experiment, name):
    """Make the next numbered folder for a run of the experiment in the given folder, and keep a copy of its code."""
    if NAME.match(name):
        raise SystemExit(f"give the name without a number; the next number is added for you (got '{name}')")
    number = max([number for number, _ in all_runs()], default=0) + 1
    out = Path(experiment) / "runs" / f"{number:03d}-{name}"
    out.mkdir(parents=True)
    code = out / "code"
    code.mkdir()
    for source in sorted(Path(experiment).glob("*.py")) + sorted(Path(experiment).glob("*.yaml")):
        shutil.copy2(source, code / source.name)
    # The code the experiment's own folder relies on, so a run's levels and views can be made again from its
    # folder alone (from experiment 018 on): the level maker and its proof, the screen environment the views
    # are drawn by, and the foundation.
    for folder in (EXPERIMENTS / "fake_levels", EXPERIMENTS / "train_screen", EXPERIMENTS.parent / "src"):
        if folder.resolve() != Path(experiment).resolve():
            (code / folder.name).mkdir()
            for source in sorted(folder.glob("*.py")) + sorted(folder.glob("*.yaml")):
                shutil.copy2(source, code / folder.name / source.name)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=EXPERIMENTS).stdout.strip()
    changed = subprocess.run(["git", "status", "--short"], capture_output=True, text=True, cwd=EXPERIMENTS).stdout
    (code / "commit.txt").write_text(f"{commit}\n" + ("with uncommitted changes:\n" + changed if changed else "clean\n"))
    return out
