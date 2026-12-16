import pytest

from gym_torcs import TorcsEnv


@pytest.fixture
def env(tmp_path):
    # Leave the usual training and validation ports free.
    with TorcsEnv(port=3010, observation_noise=0, racing_line_dir=tmp_path) as env:
        yield env
