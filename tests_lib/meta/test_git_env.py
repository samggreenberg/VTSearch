"""``tests_shared.git_env``: tests commit unsigned, whatever the user's git config says.

A cloud session's global config signs every commit through an external
program, and a hiccup there made ``git commit`` exit 128 in a throwaway repo,
failing ``test_suite_sbatch`` on a tree that had just passed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests_shared.git_env import OVERRIDES, unsign_test_commits

GIT = shutil.which("git") or "git"
FALSE = shutil.which("false") or "/bin/false"

pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="needs git")

_ENTRY = re.compile(r"GIT_CONFIG_(COUNT|KEY_\d+|VALUE_\d+)$")


@pytest.fixture
def clean_git_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No ``GIT_CONFIG_*`` entries, not even the ones the conftest added."""
    for name in list(os.environ):
        if _ENTRY.match(name):
            monkeypatch.delenv(name)
    return monkeypatch


def _entries() -> list[tuple[str, str]]:
    count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    return [(os.environ[f"GIT_CONFIG_KEY_{i}"], os.environ[f"GIT_CONFIG_VALUE_{i}"]) for i in range(count)]


def test_the_session_already_commits_unsigned() -> None:
    entries = dict(_entries())
    assert all(entries.get(key) == value for key, value in OVERRIDES.items())


def test_adds_the_overrides_once(clean_git_env: pytest.MonkeyPatch) -> None:
    unsign_test_commits()
    unsign_test_commits()
    assert _entries() == list(OVERRIDES.items())


def test_keeps_the_entries_already_there(clean_git_env: pytest.MonkeyPatch) -> None:
    clean_git_env.setenv("GIT_CONFIG_COUNT", "2")
    clean_git_env.setenv("GIT_CONFIG_KEY_0", "safe.directory")
    clean_git_env.setenv("GIT_CONFIG_VALUE_0", "*")
    clean_git_env.setenv("GIT_CONFIG_KEY_1", "commit.gpgsign")
    clean_git_env.setenv("GIT_CONFIG_VALUE_1", "true")
    unsign_test_commits()
    # The earlier entry stays; the later override is the one git applies.
    assert _entries() == [("safe.directory", "*"), ("commit.gpgsign", "true"), *OVERRIDES.items()]


def test_a_commit_succeeds_when_the_signer_fails(clean_git_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gitconfig = tmp_path / "gitconfig"
    gitconfig.write_text(
        "[user]\n\tname = t\n\temail = t@example.com\n\tsigningkey = key.pub\n"
        f'[gpg]\n\tformat = ssh\n[gpg "ssh"]\n\tprogram = {FALSE}\n[commit]\n\tgpgsign = true\n'
    )
    repo = tmp_path / "repo"
    repo.mkdir()

    def commit() -> subprocess.CompletedProcess:
        env = {**os.environ, "GIT_CONFIG_GLOBAL": str(gitconfig), "GIT_CONFIG_NOSYSTEM": "1"}
        for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            env.pop(k, None)
        return subprocess.run(  # noqa: S603  # fixed argv, no shell
            [GIT, "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "x"], env=env, capture_output=True, text=True
        )

    subprocess.run([GIT, "init", "-q", str(repo)], check=True, capture_output=True)  # noqa: S603  # fixed argv, no shell
    # The failure the suite hit, so the check below is not passing vacuously.
    assert commit().returncode == 128
    unsign_test_commits()
    r = commit()
    assert r.returncode == 0, r.stderr
