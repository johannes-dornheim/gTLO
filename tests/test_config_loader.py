"""Tests for gtlo.agents.config_loader.

These tests have no heavy dependencies (stdlib + pytest only) and should
pass in any environment, including CI without TF/stable-baselines.
"""
import pytest

from gtlo.agents.config_loader import (
    load_config,
    parse_deepdrawing_params,
    parse_dqn_params,
    parse_dst_params,
    parse_general_params,
    parse_morl_params,
)


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_returns_config_with_expected_sections(self, minimal_ini_file):
        config = load_config(str(minimal_ini_file))
        assert "general parameters" in config
        assert "morl parameters" in config
        assert "dqn parameters" in config

    def test_raises_for_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(str(tmp_path / "nonexistent.ini"))

    def test_accepts_pathlib_path_string(self, minimal_ini_file):
        # Should not raise even when path is passed as str from pathlib
        config = load_config(str(minimal_ini_file))
        assert config is not None


# ---------------------------------------------------------------------------
# parse_general_params
# ---------------------------------------------------------------------------

class TestParseGeneralParams:
    def test_returns_expected_keys(self, minimal_config):
        params = parse_general_params(minimal_config)
        assert set(params) == {
            "experiment_label", "env_id", "agent_type",
            "experiment_count", "training_steps", "eval_freq", "exp_path",
        }

    def test_string_fields(self, minimal_config):
        params = parse_general_params(minimal_config)
        assert params["experiment_label"] == "unit_test"
        assert params["env_id"] == "fruity-gym-v0"
        assert params["agent_type"] == "gTLO"

    def test_integer_fields(self, minimal_config):
        params = parse_general_params(minimal_config)
        assert isinstance(params["experiment_count"], int)
        assert isinstance(params["training_steps"], int)
        assert isinstance(params["eval_freq"], int)
        assert params["training_steps"] == 100
        assert params["eval_freq"] == 50


# ---------------------------------------------------------------------------
# parse_morl_params
# ---------------------------------------------------------------------------

class TestParseMorlParams:
    def test_returns_expected_keys(self, minimal_config):
        params = parse_morl_params(minimal_config)
        assert set(params) == {
            "hypervolume_ref", "weights_type", "outer_loop",
            "weights_count", "reward_scale",
        }

    def test_hypervolume_ref_is_list(self, minimal_config):
        params = parse_morl_params(minimal_config)
        assert isinstance(params["hypervolume_ref"], list)
        assert params["hypervolume_ref"] == [0, -25]

    def test_outer_loop_is_bool(self, minimal_config):
        params = parse_morl_params(minimal_config)
        assert isinstance(params["outer_loop"], bool)
        assert params["outer_loop"] is False

    def test_reward_scale_float(self, minimal_config):
        params = parse_morl_params(minimal_config)
        assert isinstance(params["reward_scale"], float)
        assert params["reward_scale"] == pytest.approx(0.1)

    def test_reward_scale_fallback(self, tmp_path):
        """reward_scale is optional; should default to 1.0."""
        ini = tmp_path / "no_scale.ini"
        ini.write_text(
            "[morl parameters]\n"
            "hypervolume_ref = [0, 0]\n"
            "weights_type = eql\n"
            "outer_loop = False\n"
            "weights_count = 5\n"
        )
        config = load_config(str(ini))
        params = parse_morl_params(config)
        assert params["reward_scale"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# parse_dqn_params
# ---------------------------------------------------------------------------

class TestParseDqnParams:
    def test_returns_expected_keys(self, minimal_config):
        params = parse_dqn_params(minimal_config)
        assert set(params) == {
            "batches_per_training", "buffer_size", "gamma",
            "target_network_update_freq", "extension_priorreplay", "learning_starts",
        }

    def test_types(self, minimal_config):
        params = parse_dqn_params(minimal_config)
        assert isinstance(params["batches_per_training"], int)
        assert isinstance(params["buffer_size"], int)
        assert isinstance(params["gamma"], float)
        assert isinstance(params["extension_priorreplay"], bool)
        assert isinstance(params["learning_starts"], int)

    def test_values(self, minimal_config):
        params = parse_dqn_params(minimal_config)
        assert params["gamma"] == pytest.approx(1.0)
        assert params["extension_priorreplay"] is False

    def test_learning_starts_fallback(self, tmp_path):
        """learning_starts is optional; should default to 1000."""
        ini = tmp_path / "no_ls.ini"
        ini.write_text(
            "[dqn parameters]\n"
            "dqn_batches = 1\n"
            "buffer_size = 5000\n"
            "gamma = 0.99\n"
            "target_network_update_freq = 500\n"
            "extension_priorreplay = False\n"
        )
        config = load_config(str(ini))
        params = parse_dqn_params(config)
        assert params["learning_starts"] == 1000


# ---------------------------------------------------------------------------
# parse_dst_params
# ---------------------------------------------------------------------------

class TestParseDstParams:
    def test_returns_expected_keys(self, minimal_config):
        params = parse_dst_params(minimal_config)
        assert set(params) == {
            "game_id", "max_episode_steps", "render",
            "transition_noise", "n_eval_episodes",
        }

    def test_types(self, minimal_config):
        params = parse_dst_params(minimal_config)
        assert isinstance(params["game_id"], str)
        assert isinstance(params["max_episode_steps"], int)
        assert isinstance(params["render"], bool)
        assert isinstance(params["transition_noise"], float)
        assert isinstance(params["n_eval_episodes"], int)

    def test_values(self, minimal_config):
        params = parse_dst_params(minimal_config)
        assert params["game_id"] == "van2014multi"
        assert params["max_episode_steps"] == 50
        assert params["render"] is False

    def test_optional_fallbacks(self, tmp_path):
        """transition_noise and n_eval_episodes have fallbacks."""
        ini = tmp_path / "min_dst.ini"
        ini.write_text(
            "[DST parameters]\n"
            "game_id = van2014multi\n"
            "max_episode_steps = 60\n"
            "render = False\n"
        )
        config = load_config(str(ini))
        params = parse_dst_params(config)
        assert params["transition_noise"] == pytest.approx(0.0)
        assert params["n_eval_episodes"] == 1


# ---------------------------------------------------------------------------
# parse_deepdrawing_params
# ---------------------------------------------------------------------------

class TestParseDeepDrawingParams:
    def test_r_terms_is_list_of_strings(self, minimal_config):
        params = parse_deepdrawing_params(minimal_config)
        assert isinstance(params["r_terms"], list)
        assert all(isinstance(t, str) for t in params["r_terms"])

    def test_r_terms_values(self, minimal_config):
        params = parse_deepdrawing_params(minimal_config)
        assert params["r_terms"] == ["rt_feeding", "rt_thickness"]

    def test_single_term(self, tmp_path):
        ini = tmp_path / "single_term.ini"
        ini.write_text(
            '[Deep Drawing parameters]\n'
            'reward_terms = ["rt_v_mises"]\n'
        )
        config = load_config(str(ini))
        params = parse_deepdrawing_params(config)
        assert params["r_terms"] == ["rt_v_mises"]
