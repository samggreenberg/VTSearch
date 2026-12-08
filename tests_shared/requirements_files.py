"""Read a ``requirements/*.txt`` file the way pip installs it.

The slim requirements files (``labbench*.txt``, ``image-embedders.txt``) are
hand-edited package lists that Docker images install as their whole dependency
set, so a missing entry ships an image that cannot run a feature it offers.
``tests_lib/meta/test_requirements.py`` and
``tests_lib/meta/test_dockerfile_labbench.py`` judge those files on what they
install, and share this parser so they read them alike.
"""

from __future__ import annotations

import re
from pathlib import Path

#: ``-r other.txt`` / ``--requirement other.txt``: pip installs that file too.
_INCLUDE = re.compile(r"^(?:-r|--requirement)[\s=]+(\S+)")


def normalise_requirement_name(name: str) -> str:
    """A distribution name in PEP 503 normal form: ``"imageio_ffmpeg"`` -> ``"imageio-ffmpeg"``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_packages(path: Path) -> set[str]:
    """Every package installing the requirements file *path* gets, following its ``-r`` includes.

    A per-media-type LabBench file (``labbench-audio.txt``) is the shared core
    plus that type's deps, so it is judged on what pip actually installs.
    Names come back normalised (:func:`normalise_requirement_name`).
    """
    pkgs: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        include = _INCLUDE.match(line)
        if include:
            pkgs |= requirement_packages(path.parent / include.group(1))
            continue
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        name = re.split(r"[>=<!;\[\]]", line)[0].strip()
        if name:
            pkgs.add(normalise_requirement_name(name))
    return pkgs
