"""VAEP training must be reproducible: same inputs, same models."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("socceraction")
from socceraction.vaep import features as vaep_fs  # noqa: E402

from skm.models.vaep_sklearn import SklearnVAEP  # noqa: E402


def _xy(n=300, seed=0):
    model = SklearnVAEP()
    cols = vaep_fs.feature_column_names(model.xfns, model.nb_prev_actions)
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
    y = pd.DataFrame(
        {
            "scores": X[cols[0]] + rng.normal(size=n) > 1.0,
            "concedes": X[cols[1]] + rng.normal(size=n) > 1.0,
        }
    )
    return X, y


def _probs(seed):
    X, y = _xy()
    m = SklearnVAEP().fit(X, y, seed=seed)
    cols = vaep_fs.feature_column_names(m.xfns, m.nb_prev_actions)
    return np.column_stack([m._models[c].predict_proba(X[cols])[:, 1] for c in y.columns])


def test_fit_is_reproducible():
    # Disturb the global RNG between fits: the split must not depend on it.
    a = _probs(seed=42)
    np.random.seed(123)
    np.random.rand(10)
    b = _probs(seed=42)
    np.testing.assert_array_equal(a, b)


def test_seed_controls_split():
    assert not np.array_equal(_probs(seed=42), _probs(seed=7))
