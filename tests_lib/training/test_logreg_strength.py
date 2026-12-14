"""``logreg_strength_params`` regularises the same on both sides of scikit-learn 1.10's ``C`` to ``alpha`` change.

scikit-learn 1.10 deprecates ``LogisticRegression(C=...)`` for ``alpha``, documented
as ``C = 1 / alpha``, and earlier releases have no ``alpha``.  The helper names
whichever keyword the installed release takes.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

from vtscore.training.logreg import logreg_strength_params


def test_names_the_keyword_the_installed_release_takes():
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        assert logreg_strength_params(4.0) == {"alpha": 0.25}
    else:
        assert logreg_strength_params(4.0) == {"C": 4.0}


def test_a_larger_c_still_means_weaker_regularisation_and_warns_of_nothing():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=80) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        strong = LogisticRegression(max_iter=2000).set_params(**logreg_strength_params(0.01)).fit(X, y)
        weak = LogisticRegression(max_iter=2000).set_params(**logreg_strength_params(100.0)).fit(X, y)
    assert np.linalg.norm(weak.coef_) > np.linalg.norm(strong.coef_)
