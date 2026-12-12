"""Keep the developer's commit signing out of the git repos tests make.

Nine test files build throwaway repos and commit in them.  Their ``git``
inherits the user's global config, and a cloud session's sets
``commit.gpgsign = true`` with an external signer (``gpg.ssh.program``), so
every one of those commits was signed by the session's signing service.  When
that service hiccups, as it can under a full ``-n auto`` run, ``git commit``
exits 128 ("failed to write commit object") and an unrelated test fails:
``test_ahead_of_origin_is_refused_not_corrected`` did, on a tree that passed
the run before.

:func:`unsign_test_commits` turns signing off for the session.  It uses git's
``GIT_CONFIG_COUNT`` / ``GIT_CONFIG_KEY_<n>`` / ``GIT_CONFIG_VALUE_<n>``
variables, which outrank every config file, so the rest of the user's config
(the proxy, ``core.checkStat``) still applies.  Both conftests call it at
import, so every xdist worker and every subprocess a test starts inherits it.
No test needs a signed commit, and the suite never commits to the checkout
itself.

Standard library only, like :mod:`tests_shared.data_dir`, which it sits beside.
"""

from __future__ import annotations

import os

#: What every git the session starts is told, whatever the user's config says.
OVERRIDES = {"commit.gpgsign": "false", "tag.gpgsign": "false"}


def unsign_test_commits() -> None:
    """Append :data:`OVERRIDES` to the environment's ``GIT_CONFIG_*`` entries.

    Entries already there are kept.  Idempotent: a key whose last entry already
    holds the override's value is not added again, so a worker or the second
    conftest of a two-tree run, which inherit the first call, add nothing.
    """
    try:
        count = max(0, int(os.environ.get("GIT_CONFIG_COUNT", "0")))
    except ValueError:
        count = 0
    last = {
        os.environ.get(f"GIT_CONFIG_KEY_{i}", ""): os.environ.get(f"GIT_CONFIG_VALUE_{i}", "") for i in range(count)
    }
    for key, value in OVERRIDES.items():
        if last.get(key) == value:
            continue
        os.environ[f"GIT_CONFIG_KEY_{count}"] = key
        os.environ[f"GIT_CONFIG_VALUE_{count}"] = value
        count += 1
    os.environ["GIT_CONFIG_COUNT"] = str(count)
