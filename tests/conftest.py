"""Shared pytest fixtures for the gTLO test suite."""
import textwrap
from pathlib import Path

import gym
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Minimal INI configuration (mirrors the real preset format)
# ---------------------------------------------------------------------------

_MINIMAL_INI = textwrap.dedent("""\
    [general parameters]
    experiment_label = unit_test
    env_id = fruity-gym-v0
    agent_type = gTLO
    experiment_storage = /tmp/gtlo_test
    run_count = 1
    steps_count = 100
    eval_frequency = 50

    [morl parameters]
    hypervolume_ref = [0, -25]
    reward_scale = 0.1
    weights_type = eql
    weights_count = 5
    weights_min = 0.05
    weights_max = 10.0
    outer_loop = False

    [gtlo parameters]

    [dqn parameters]
    dqn_batches = 2
    buffer_size = 10000
    gamma = 1.0
    target_network_update_freq = 500
    extension_priorreplay = False

    [Deep Drawing parameters]
    reward_terms = ["rt_feeding", "rt_thickness"]

    [DST parameters]
    game_id = van2014multi
    max_episode_steps = 50
    render = False
""")


@pytest.fixture
def minimal_ini_file(tmp_path: Path) -> Path:
    """Write a minimal valid INI config to a temp file and return its path."""
    cfg_path = tmp_path / "test_config.ini"
    cfg_path.write_text(_MINIMAL_INI)
    return cfg_path


@pytest.fixture
def minimal_config(minimal_ini_file):
    """Return a loaded ConfigParser built from the minimal INI fixture."""
    from gtlo.agents.config_loader import load_config
    return load_config(str(minimal_ini_file))


# ---------------------------------------------------------------------------
# Lightweight mock Gym environment (no FruitAPI dependency)
# ---------------------------------------------------------------------------

class _MockFlatEnv(gym.Env):
    """Minimal Gym-like environment with a 2-D flat observation and vector reward.

    Designed to be injected into environment wrappers without requiring any
    optional dependencies (fruit, pygame, stable_baselines).
    """

    ENV_ID = "mock-flat-v0"
    graphical_state = False
    reward_range = (-float("inf"), float("inf"))

    def __init__(self, obs_dim=2, n_actions=4):
        self.observation_space = gym.spaces.Box(
            low=np.zeros(obs_dim, dtype=np.float32),
            high=np.ones(obs_dim, dtype=np.float32),
            shape=(obs_dim,),
        )
        self.action_space = gym.spaces.Discrete(n_actions)
        self._done = False
        self._obs = np.zeros(obs_dim, dtype=np.float32)

    def step(self, action):
        return self._obs.copy(), np.array([1.0, -1.0]), self._done, {}

    def reset(self, **kwargs):
        self._obs = np.zeros_like(self._obs)
        return self._obs.copy()

    def _is_done(self):
        return self._done


@pytest.fixture
def mock_flat_env():
    """Return a fresh _MockFlatEnv instance."""
    return _MockFlatEnv()
