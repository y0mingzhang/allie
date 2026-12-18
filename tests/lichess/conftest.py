import pytest

from allie.lichess import strength
from allie.lichess.engine import Engine
from allie.lichess.reference import Engine as Net

from .tiny import build


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A directory with a small random model and lookahead."""
    out = tmp_path_factory.mktemp("tiny")
    build(out)
    return out


@pytest.fixture(scope="session")
def engine(tiny):
    return Engine(Net(tiny / "model.safetensors", tiny / "look.safetensors"), strength.load())
