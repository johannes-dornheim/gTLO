"""Environment factory for gTLO experiments.

Provides functions to build training and evaluation environments for each
supported environment type (DST, Deep Drawing).  Centralising construction
here eliminates the duplicated wrapper-chain logic in ``morl_agent.py`` and
makes individual pieces independently testable.

Note:
    Environment-specific imports (``gym_fem``, ``fruit``) are done lazily
    inside each factory function so that the module can be imported without
    requiring all optional dependencies to be installed.
"""
import gym


def build_dst_games(dst_params: dict):
    """Instantiate training and evaluation Deep-Sea-Treasure game objects.

    Args:
        dst_params: Dictionary produced by
            :func:`~gtlo.agents.config_loader.parse_dst_params`.

    Returns:
        Tuple ``(dst_game, eval_dst_game)`` — two independent game instances
        with identical configuration.

    Raises:
        NotImplementedError: If ``dst_params['game_id']`` is not supported.
    """
    from gtlo.fruityGym import NamedDeepSeaTreasure

    game_id = dst_params['game_id']
    if game_id == 'van2014multi':
        common_kwargs = dict(
            graphical_state=True,
            width=10,
            seed=100,
            render=dst_params['render'],
            max_treasure=124,
            speed=1000,
            transition_noise=dst_params['transition_noise'],
            min_depth=1,
            min_vertical_step=0,
            named_game='van2014multi',
        )
        dst_game = NamedDeepSeaTreasure(**common_kwargs)
        eval_dst_game = NamedDeepSeaTreasure(**common_kwargs)
        return dst_game, eval_dst_game
    else:
        raise NotImplementedError(f"DST game_id {game_id!r} is not supported by env_factory.")


def build_training_env(env_type: str, env_id: str, *,
                       dst_params: dict = None, dst_game=None,
                       dd_params: dict = None, outdir=None):
    """Build the training environment (without ``DynamicConfigurationWrapper``).

    Args:
        env_type: ``'dst'`` or ``'deepdrawing'``.
        env_id: Gym environment ID string.
        dst_params: Parsed DST parameters (required when ``env_type='dst'``).
        dst_game: Pre-instantiated DST game object (required for DST).
        dd_params: Parsed Deep-Drawing parameters (required for deep drawing).
        outdir: Output directory used by the FEM CSV logger.

    Returns:
        A Gym environment ready to be wrapped with
        :class:`~gtlo.fruityGym.DynamicConfigurationWrapper`.

    Raises:
        NotImplementedError: If ``env_type`` is not recognised.
    """
    if env_type == 'dst':
        from fruit.envs.juice import FruitEnvironment
        from fruit.state.processor import AtariProcessor
        fruit_env = FruitEnvironment(
            dst_game,
            max_episode_steps=dst_params['max_episode_steps'] - 1,
            state_processor=AtariProcessor(),
        )
        return gym.make('fruity-gym-v0', fruit_env=fruit_env)

    elif env_type == 'deepdrawing':
        from gtlo.morl_gym_fem import DeepDrawingMORLWrapper
        from gym_fem.fem_env import FEMCSVLogger
        env = gym.make(env_id)
        env = DeepDrawingMORLWrapper(env, r_terms=dd_params['r_terms'], prohibit_negative_rewards=True)
        env = FEMCSVLogger(env, outdir=outdir)
        return env

    else:
        raise NotImplementedError(f"Environment type {env_type!r} is not supported.")


def build_eval_env(env_type: str, env_id: str, *,
                   dst_params: dict = None, eval_dst_game=None,
                   dd_params: dict = None, outdir=None):
    """Build the evaluation environment (without ``DynamicConfigurationWrapper``).

    Mirrors :func:`build_training_env` but uses the evaluation game instance
    and, for Deep Drawing, creates a dedicated ``eval_logs`` subdirectory.

    Args:
        env_type: ``'dst'`` or ``'deepdrawing'``.
        env_id: Gym environment ID string.
        dst_params: Parsed DST parameters (required for DST).
        eval_dst_game: Pre-instantiated evaluation DST game object.
        dd_params: Parsed Deep-Drawing parameters (required for deep drawing).
        outdir: Base output directory.  ``eval_logs/`` is created inside it.

    Returns:
        A Gym environment ready to be wrapped with
        :class:`~gtlo.fruityGym.DynamicConfigurationWrapper`.

    Raises:
        NotImplementedError: If ``env_type`` is not recognised.
    """
    if env_type == 'dst':
        from fruit.envs.juice import FruitEnvironment
        from fruit.state.processor import AtariProcessor
        eval_fruit_env = FruitEnvironment(
            eval_dst_game,
            max_episode_steps=dst_params['max_episode_steps'] - 1,
            state_processor=AtariProcessor(),
        )
        return gym.make('fruity-gym-v0', fruit_env=eval_fruit_env)

    elif env_type == 'deepdrawing':
        from gtlo.morl_gym_fem import DeepDrawingMORLWrapper
        from gym_fem.fem_env import FEMCSVLogger
        eval_log_outdir = outdir / 'eval_logs'
        eval_log_outdir.mkdir()
        env = gym.make(env_id)
        env = DeepDrawingMORLWrapper(env, r_terms=dd_params['r_terms'])
        env = FEMCSVLogger(env, outdir=eval_log_outdir)
        return env

    else:
        raise NotImplementedError(f"Environment type {env_type!r} is not supported.")
