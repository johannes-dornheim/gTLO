"""Tests for gtlo.sb_callbacks.

Requires stable_baselines and fruit.  The entire module is skipped when
either dependency is absent.
"""
import numpy as np
import pytest

pytest.importorskip("stable_baselines", reason="stable_baselines not installed")
pytest.importorskip("fruit", reason="fruit (FruitAPI) not installed")

from unittest.mock import MagicMock, patch

from gtlo.sb_callbacks import MORLEvaluation, RandomConfigurationSetter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_eval_env(pareto_front=None):
    """Return a minimal mock compatible with MORLEvaluation.__init__."""
    env = MagicMock()
    if pareto_front is not None:
        env.unwrapped.fruit_env.game.get_pareto_solutions.return_value = pareto_front
    else:
        env.unwrapped.fruit_env.game.get_pareto_solutions.side_effect = AttributeError
    return env


# ---------------------------------------------------------------------------
# MORLEvaluation — initialisation
# ---------------------------------------------------------------------------

class TestMORLEvaluationInit:
    def test_pareto_hv_computed_when_available(self, tmp_path):
        pareto_front = [[1, -1], [2, -2]]
        env = _make_eval_env(pareto_front=pareto_front)
        configurations = np.array([[0.5, 0.5]])
        manipulator = MagicMock()

        with patch("gtlo.sb_callbacks.HVCalculator") as mock_hv:
            mock_hv.get_volume_from_array.return_value = 3.14
            cb = MORLEvaluation(
                eval_env=env,
                configurations=configurations,
                manipulator=manipulator,
                hypervolume_ref_point=[0, 0],
                logdir=None,
            )
        assert cb.pareto_hv == pytest.approx(3.14)

    def test_pareto_hv_none_when_env_has_no_pareto(self, tmp_path):
        env = _make_eval_env(pareto_front=None)
        configurations = np.array([[0.5, 0.5]])
        cb = MORLEvaluation(
            eval_env=env,
            configurations=configurations,
            manipulator=MagicMock(),
            logdir=None,
        )
        assert cb.pareto_hv is None

    def test_default_hypervolume_ref(self):
        env = _make_eval_env()
        cb = MORLEvaluation(eval_env=env, configurations=np.array([[0.5, 0.5]]),
                            manipulator=MagicMock(), logdir=None)
        assert cb.hypervolume_ref_point == [0, 0]

    def test_csv_logger_created_when_logdir_given(self, tmp_path):
        env = _make_eval_env()
        cb = MORLEvaluation(eval_env=env, configurations=np.array([[0.5, 0.5]]),
                            manipulator=MagicMock(), logdir=tmp_path)
        assert cb.csv_logger is not None


# ---------------------------------------------------------------------------
# RandomConfigurationSetter
# ---------------------------------------------------------------------------

class TestRandomConfigurationSetter:
    def test_initial_configuration_set(self):
        configs = np.array([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]])
        wrapper = MagicMock()
        setter = RandomConfigurationSetter(configurations=configs, scal_wrapper=wrapper)
        # set_next_configuration should have been called once on init
        wrapper.set_next_configuration.assert_called_once()
        called_with = wrapper.set_next_configuration.call_args[0][0]
        assert any(np.array_equal(called_with, cfg) for cfg in configs)

    def test_new_config_set_when_episode_done(self):
        configs = np.array([[0.2, 0.8], [0.5, 0.5]])
        wrapper = MagicMock()
        setter = RandomConfigurationSetter(configurations=configs, scal_wrapper=wrapper)

        # Simulate a step where the env is done
        training_env = MagicMock()
        training_env._is_done.return_value = True
        setter.locals = {"self": MagicMock()}
        setter.locals["self"].env.unwrapped = training_env

        call_count_before = wrapper.set_next_configuration.call_count
        setter._on_step()
        assert wrapper.set_next_configuration.call_count == call_count_before + 1

    def test_no_config_change_mid_episode(self):
        configs = np.array([[0.2, 0.8], [0.5, 0.5]])
        wrapper = MagicMock()
        setter = RandomConfigurationSetter(configurations=configs, scal_wrapper=wrapper)

        training_env = MagicMock()
        training_env._is_done.return_value = False
        setter.locals = {"self": MagicMock()}
        setter.locals["self"].env.unwrapped = training_env

        call_count_before = wrapper.set_next_configuration.call_count
        setter._on_step()
        assert wrapper.set_next_configuration.call_count == call_count_before
