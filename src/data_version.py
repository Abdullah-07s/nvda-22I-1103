import hashlib
import subprocess
from pathlib import Path

import yaml


def dvc_md5(dvc_file="data/nvda.csv.dvc"):
    """Return the md5 string from the .dvc file: outs[0]['md5']."""
    with open(dvc_file, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    return str(meta["outs"][0]["md5"])


def git_info():
    """Return {'commit': <full sha>, 'dirty': bool}.
    Both are None if git is missing or can't report (e.g. not a repository).
    """
    def run(*args):
        return subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=30,
        ).stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
        dirty = bool(run(
            "status", "--porcelain", "--untracked-files=no",
            "--", ".", ":(exclude)data/nvda.csv.dvc",
        ))
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}