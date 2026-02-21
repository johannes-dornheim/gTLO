"""Tests for gtlo.fruityGym environment wrappers.

The wrappers under test (StaticScalarizationWrapper, DynamicConfigurationWrapper)
do not use FruitAPI at runtime — they only call the Gym wrapper interface.
However, *importing* fruityGym requires the 'fruit' package (top-level
imports).  This module therefore uses pytest.importorskip so the entire file
is skipped when fruit is not installed.
"""
import numpy as np
import pytest

# Skip whole module if fruit is not available.
pytest.importorskip("fruit", reason="fruit (FruitAPI) not installed")

from gtlo.fruityGym import DynamicConfigurationWrapper, StaticScalarizationWrapper


# ---------------------------------------------------------------------------
# StaticScalarizationWrapper
# ---------------------------------------------------------------------------

class TestStaticScalarizationWrapper:
    """StaticScalarizationWrapper applies a fixed weight vector every step."""

    def test_scalarizes_step_reward(self, mock_flat_env):
        # mock_flat_env returns reward [1.0, -1.0]; config [0.5, 0.5]
        # mean([0.5*1, 0.5*(-1)]) = mean([0.5, -0.5]) = 0.0
        wrapper = StaticScalarizationWrapper(mock_flat_env, [0.5, 0.5])
        wrapper.reset()
        _, r, _, _ = wrapper.step(0)
        assert r == pytest.approx(0.0)

    def test_observation_unchanged(self, mock_flat_env):
        wrapper = StaticScalarizationWrapper(mock_flat_env, [1.0, 0.0])
        obs = wrapper.reset()
        assert obs.shape == mock_flat_env.observation_space.shape

    def test_asymmetric_weights(self, mock_flat_env):
        # reward [1.0, -1.0]; config [1.0, 0.0] → mean([1.0, 0.0]) = 0.5
        wrapper = StaticScalarizationWrapper(mock_flat_env, [1.0, 0.0])
        wrapper.reset()
        _, r, _, _ = wrapper.step(0)
        assert r == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# DynamicConfigurationWrapper — observation space extension
# ---------------------------------------------------------------------------

class TestDynamicConfigurationWrapperObsSpace:
    """DynamicConfigurationWrapper extends the observation space."""

    def _make_wrapper(self, mock_flat_env, configs):
        return DynamicConfigurationWrapper(
            mock_flat_env,
            initial_configuration=configs[0],
            configurations=configs,
            reward_manipulator=None,
            manipulate_state=True,
            step_state=False,
        )

    def test_observation_space_extended(self, mock_flat_env):
        configs = np.array([[0.3, 0.7], [0.5, 0.5], [0.7, 0.3]])
        orig_dim = mock_flat_env.observation_space.shape[0]  # 2
        wrapper = self._make_wrapper(mock_flat_env, configs)
        assert wrapper.observation_space.shape == (orig_dim + 2,)

    def test_reset_returns_extended_observation(self, mock_flat_env):
        configs = np.array([[0.3, 0.7], [0.5, 0.5]])
        wrapper = self._make_wrapper(mock_flat_env, configs)
        obs = wrapper.reset()
        assert obs.shape == (4,)

    def test_step_returns_extended_observation(self, mock_flat_env):
        configs = np.array([[0.3, 0.7], [0.5, 0.5]])
        wrapper = self._make_wrapper(mock_flat_env, configs)
        wrapper.reset()
        obs, _, _, _ = wrapper.step(0)
        assert obs.shape == (4,)


# ---------------------------------------------------------------------------
# DynamicConfigurationWrapper — configuration switching
# ---------------------------------------------------------------------------

class TestDynamicConfigurationWrapperConfigSwitch:
    def _make_wrapper(self, env, configs):
        return DynamicConfigurationWrapper(
            env,
            initial_configuration=configs[0],
            configurations=configs,
            reward_manipulator=None,
            manipulate_state=True,
        )

    def test_config_appended_to_observation(self, mock_flat_env):
        configs = np.array([[0.2, 0.8]])
        wrapper = self._make_wrapper(mock_flat_env, configs)
        obs = wrapper.reset()
        # Last 2 elements should be the configuration
        np.testing.assert_array_almost_equal(obs[-2:], configs[0])

    def test_set_next_configuration_applied_on_reset(self, mock_flat_env):
        configs = np.array([[0.1, 0.9], [0.6, 0.4]])
        wrapper = self._make_wrapper(mock_flat_env, configs)
        wrapper.set_next_configuration(configs[1])
        obs = wrapper.reset()
        np.testing.assert_array_almost_equal(obs[-2:], configs[1])

    def test_configuration_unchanged_mid_episode(self, mock_flat_env):
        configs = np.array([[0.1, 0.9], [0.6, 0.4]])
        wrapper = self._make_wrapper(mock_flat_env, configs)
        wrapper.reset()
        # Queue a new config but don't reset yet
        wrapper.set_next_configuration(configs[1])
        obs, _, _, _ = wrapper.step(0)
        # Configuration should still be the original one
        np.testing.assert_array_almost_equal(obs[-2:], configs[0])

    def test_step_count_resets_on_episode_end(self, mock_flat_env):
        configs = np.array([[0.5, 0.5]])
        wrapper = self._make_wrapper(mock_flat_env, configs)
        wrapper.reset()
        # Simulate a terminal step by making the mock env return done=True
        mock_flat_env._done = True
        _, _, done, _ = wrapper.step(0)
        assert done
        assert wrapper.steps == 0
