"""eval.score.training_code: a published checkpoint outlives changes to the code that trained it, with a warning; a run's doesn't."""

import pytest

from allie.eval.score import training_code
from allie.train.provenance import source_hashes


def test_changed_code():
    state = dict(source_sha256=source_hashes() | {"train/tail.py": "0" * 64})
    with pytest.warns(UserWarning, match="release: train/tail.py;"):
        training_code(state, published=True)
    with pytest.raises(AssertionError, match="not the code"):
        training_code(state)
