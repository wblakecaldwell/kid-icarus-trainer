"""Makes everything that is shown for a finished training run, in one command: its graph, its level pictures and its three videos.

Run from the repository root:
    venv/bin/python -m experiments.after_run RUN [plan] [redo=videos,pictures]

RUN is a run's number ("17") or its name. It calls the scripts that already
make each thing, in this order, fastest first, and stops at the first one
that fails:

1. the graph (gym runs only): experiments.train_gym.graph RUN, which writes
   progress.svg in the run's folder; a copy goes to
   docs/images/expNNN-progress.svg, for the training notes (AGENTS.md
   section 14). It is always drawn again; it is cheap, and a run may have
   been drawn part-way through its training;
2. three pictures of the levels it trained on (gym runs only):
   experiments.fake_levels.gym_showcase POOL NNN-name, into gym-levels/
   beside repo/. POOL is read from the run's config.yaml;
3. the three five-minute videos (every run with a saved player):
   experiments.record_video RUN, into videos/ beside repo/ (AGENTS.md
   section 13).

Pictures and videos that already exist are left alone unless redo=videos or redo=pictures is passed. A run that stopped before it
saved a player (CUT-SHORT.txt, D-025) gets no videos.

With plan, it prints what it would do and does nothing.

It does not write the log entry, the timeline row or the notes on the
videos; those need words, and are listed at the end as a reminder. Pictures
and videos only; nothing is judged.
"""

import functools
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from experiments.runs import find_run

print = functools.partial(print, flush=True)  # so these lines keep their place among the called scripts' output

REPO = Path(__file__).parent.parent
PROJECT = REPO.parent
PYTHON = REPO / "venv" / "bin" / "python"
VIDEO_KINDS = ("game", "model-view", "side-by-side")
PICTURES = 3


def steps(run, redo):
    """Each thing to make, as (what it is, the command, why it is skipped or None, what to do after)."""
    number, gym = str(int(run.name[:3])), run.parent.parent.name == "train_gym"
    found = []
    if gym:
        image = REPO / "docs" / "images" / f"exp{run.name[:3]}-progress.svg"
        found.append(("the graph", ["experiments.train_gym.graph", number], None,
                      lambda: copy_if_changed(run / "progress.svg", image)))
        pool = yaml.safe_load((run / "config.yaml").read_text()).get("pool")
        pictures = [PROJECT / "gym-levels" / f"{run.name}-levels-{n}.png" for n in range(1, PICTURES + 1)]
        skip = ("the run's config.yaml names no pool" if not pool
                else "they exist; redo=pictures makes them again" if all(p.exists() for p in pictures) and "pictures" not in redo
                else None)
        found.append(("the level pictures", ["experiments.fake_levels.gym_showcase", str(pool), run.name, str(PICTURES)], skip, None))
    videos = [PROJECT / "videos" / f"{run.name}-{kind}.mp4" for kind in VIDEO_KINDS]
    skip = ("no player was saved (CUT-SHORT.txt)" if not (run / "model.zip").exists()
            else "they exist; redo=videos makes them again" if all(v.exists() for v in videos) and "videos" not in redo
            else None)
    found.append(("the three videos", ["experiments.record_video", number], skip, None))
    return found


def copy_if_changed(source, target):
    """Copies the graph into docs/images/ and says whether the copy there changed."""
    before = target.read_bytes() if target.exists() else None
    shutil.copy2(source, target)
    said = "new" if before is None else "unchanged" if before == target.read_bytes() else "changed"
    print(f"  copied to {target.relative_to(PROJECT)} ({said})")


def main():
    run = find_run(sys.argv[1])
    words = sys.argv[2:]
    plan = "plan" in words
    redo = next((word.split("=", 1)[1].split(",") for word in words if word.startswith("redo=")), [])
    print(f"Run {run.name}, in {run.relative_to(PROJECT)}" + (" (plan only: nothing is made)" if plan else ""))
    for what, command, skip, after in steps(run, redo):
        shown = "venv/bin/python -m " + " ".join(command)
        if skip:
            print(f"- {what}: skipped, {skip}")
            continue
        print(f"- {what}: {shown}")
        if plan:
            continue
        if subprocess.run([str(PYTHON), "-m", *command], cwd=REPO).returncode != 0:
            raise SystemExit(f"Stopped: {what} failed. Nothing after it was made.")
        if after:
            after()
    print("Still to do by hand, in the same piece of work (AGENTS.md sections 12 to 14):"
          " the log entry, the timeline row, a row under \"Videos\" for each new video,"
          " the graph shown in the notes, and the \"Log runs:\" lines.")


if __name__ == "__main__":
    main()
