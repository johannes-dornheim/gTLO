"""Tests for gtlo.agents.env_factory.

The factory module uses lazy imports, so it can be imported without any heavy
dependencies.  Tests that exercise the actual environment construction are
marked ``slow`` and skip when the required packages are absent.
"""
import pytest

from gtlo.agents.env_factory import build_eval_env, build_training_env


# ---------------------------------------------------------------------------
# Unknown environment type — no dependencies needed
# ---------------------------------------------------------------------------

class TestUnknownEnvType:
    def test_build_training_env_raises_for_unknown_type(self):
        with pytest.raises(NotImplementedError, match="not supported"):
            build_training_env("unknown_env", "some-id-v0")

    def test_build_eval_env_raises_for_unknown_type(self):
        with pytest.raises(NotImplementedError, match="not supported"):
            build_eval_env("unknown_env", "some-id-v0")


# ---------------------------------------------------------------------------
# DST factory — requires fruit
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestBuildDstEnv:
    """Exercises DST environment construction end-to-end."""

    @pytest.fixture(autouse=True)
    def _require_fruit(self):
        pytest.importorskip("fruit", reason="fruit (FruitAPI) not installed")

    def test_build_dst_games_returns_two_instances(self, minimal_config):
        from gtlo.agents.config_loader import parse_dst_params
        from gtlo.agents.env_factory import build_dst_games

        dst_params = parse_dst_params(minimal_config)
        dst_game, eval_dst_game = build_dst_games(dst_params)
        assert dst_game is not eval_dst_game

    def test_build_training_env_dst_returns_gym_env(self, minimal_config):
        import gym

        from gtlo.agents.config_loader import parse_dst_params
        from gtlo.agents.env_factory import build_dst_games, build_training_env

        dst_params = parse_dst_params(minimal_config)
        dst_game, _ = build_dst_games(dst_params)
        env = build_training_env("dst", "fruity-gym-v0",
                                 dst_params=dst_params, dst_game=dst_game)
        assert isinstance(env, gym.Env)
        env.close()

    def test_build_eval_env_dst_returns_gym_env(self, minimal_config):
        import gym

        from gtlo.agents.config_loader import parse_dst_params
        from gtlo.agents.env_factory import build_dst_games, build_eval_env

        dst_params = parse_dst_params(minimal_config)
        _, eval_dst_game = build_dst_games(dst_params)
        env = build_eval_env("dst", "fruity-gym-v0",
                             dst_params=dst_params, eval_dst_game=eval_dst_game)
        assert isinstance(env, gym.Env)
        env.close()

    def test_build_dst_games_raises_for_unknown_game_id(self, tmp_path):
        from gtlo.agents.config_loader import load_config
        from gtlo.agents.env_factory import build_dst_games

        ini = tmp_path / "bad_game.ini"
        ini.write_text(
            "[DST parameters]\n"
            "game_id = nonexistent_game\n"
            "max_episode_steps = 50\n"
            "render = False\n"
        )
        config = load_config(str(ini))
        from gtlo.agents.config_loader import parse_dst_params
        dst_params = parse_dst_params(config)
        with pytest.raises(NotImplementedError):
            build_dst_games(dst_params)
