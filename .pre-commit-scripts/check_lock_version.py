#!/usr/bin/env python3
"""Pre-commit hook: refuse a commit whose uv.lock lags the project version.

`uv.lock` records the project's own version. A commit that bumps
`pyproject.toml` without that line leaves the lock one version behind,
and the next `uv run` rewrites it with nothing to commit it.

The check reads the *staged* `pyproject.toml` and `uv.lock`. It never
writes: run with `--fix` to set the lock's own `version` line from the
working-tree `pyproject.toml`. Only that line changes; no dependency is
re-resolved.

Projects with no `uv.lock`, no static `[project] version`, or no entry
for themselves in the lock are skipped.
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

PYPROJECT = "pyproject.toml"
LOCK = "uv.lock"


def _staged(path: str) -> str | None:
    """Return the staged content of `path`, or ``None`` if not tracked."""
    result = subprocess.run(
        ["git", "show", f":{path}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout if result.returncode == 0 else None


def _project(pyproject_text: str) -> tuple[str, str] | None:
    """Return the project's normalized name and static version."""
    project = tomllib.loads(pyproject_text).get("project", {})
    name, version = project.get("name"), project.get("version")
    if not isinstance(name, str) or not isinstance(version, str):
        return None
    # uv writes the normalized name: lower case, runs of `-_.` as `-`.
    return re.sub(r"[-_.]+", "-", name).lower(), version


def _lock_version(lock_text: str, name: str) -> str | None:
    """Return the lock's version for package `name`, if it has one."""
    for package in tomllib.loads(lock_text).get("package", []):
        if package.get("name") == name:
            return package.get("version")
    return None


def _fix() -> int:
    """Set the working-tree lock's own version from pyproject.toml."""
    lock = Path(LOCK)
    project = _project(Path(PYPROJECT).read_text(encoding="utf-8"))
    if project is None or not lock.exists():
        print("Nothing to fix: no static project version or no uv.lock.")
        return 0
    name, version = project
    text = lock.read_text(encoding="utf-8")
    new_text, n = re.subn(
        rf'(^\[\[package\]\]\nname = "{re.escape(name)}"\nversion = ")'
        r'[^"]+(")',
        rf"\g<1>{version}\g<2>",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n == 0:
        print(f"uv.lock has no entry for {name}; nothing changed.")
        return 1
    if new_text != text:
        lock.write_text(new_text, encoding="utf-8")
        print(f"Set {name}'s version in uv.lock to {version}.")
    return 0


def _check() -> int:
    """Fail when the staged lock's own version differs from pyproject."""
    pyproject_text, lock_text = _staged(PYPROJECT), _staged(LOCK)
    if pyproject_text is None or lock_text is None:
        return 0
    project = _project(pyproject_text)
    if project is None:
        return 0
    name, version = project
    locked = _lock_version(lock_text, name)
    if locked is None or locked == version:
        return 0
    print(
        f"ERROR: pyproject.toml is at {version} but uv.lock still records"
        f" {name} {locked}."
    )
    print("Update that one line and stage it:")
    print(
        "  uv run --no-sync python .pre-commit-scripts/check_lock_version.py"
        " --fix"
    )
    print("  git add uv.lock")
    return 1


if __name__ == "__main__":
    sys.exit(_fix() if "--fix" in sys.argv[1:] else _check())
