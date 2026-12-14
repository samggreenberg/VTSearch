"""Blueprint for detector-registry routes: the one API that creates, edits and deletes detectors.

Every registered detector is backed by a labelset file on disk and a head
that lives only in :class:`~vtsearch.state.DetectorContext` once the user
loads the detector.  The files are the registry's private persistence: the
routes here are id-keyed, check the caller's access, and keep the entry and
the file in step (#5791).

The routes share one blueprint, ``detectors_registry_bp``, and are split by
what they do to a detector:

* :mod:`~vtsearch.routes.detectors.registry.listing` - list the registry,
  register a new detector, seed one from a label importer.
* :mod:`~vtsearch.routes.detectors.registry.combining` - combine detectors
  into a new one.
* :mod:`~vtsearch.routes.detectors.registry.loading` - load, unload and delete
  a detector, and cancel a load.
* :mod:`~vtsearch.routes.detectors.registry.editing` - rename a detector,
  replace its examples, toggle its AutoFind flag, set its readers.
* :mod:`~vtsearch.routes.detectors.registry.stats` - the Stats window and
  Browse Positives.

The blueprint and the helpers the routes share (the one create path, the
name-collision check, the access checks) live in
:mod:`~vtsearch.routes.detectors.registry._common`, so no route module imports
this package.  A route registers when its module is imported, which is what
the import below is for: a module left out of it loses its endpoints.

Built on ``flask_smorest`` so the routes are described in
``/api/openapi.json``, except for ``POST /from-labelset/<importer>``, which
takes plugin-dependent fields and declares no schema (see
"Routes with no typed schema" in ``docs/API.md``).

**Patch targets** follow the route module that looks a name up: stubbing the
listing's ``_read_detector`` means patching
:mod:`~vtsearch.routes.detectors.registry.listing`, not this package.
"""

from vtsearch.routes.detectors.registry import combining, editing, listing, loading, stats  # noqa: F401
from vtsearch.routes.detectors.registry._common import detectors_registry_bp

__all__ = ["detectors_registry_bp"]
