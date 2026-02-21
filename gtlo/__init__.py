"""gTLO — Generalized and Non-linear Multi-Objective Deep Reinforcement Learning.

Importing this package registers the ``fruity-gym-v0`` Gym environment so
that ``gym.make('fruity-gym-v0', fruit_env=...)`` works after ``import gtlo``.

See Also:
    :mod:`gtlo.fruityGym` — environment wrappers.
    :mod:`gtlo.sb_customizations` — DQN policy extensions.
    :mod:`gtlo.agents.morl_agent` — training entry point.
"""
from gym.envs.registration import register

try:
    from gtlo.fruityGym import FruityGymEnv
except ModuleNotFoundError as exc:
    if exc.name not in {"fruit", "pygame"}:
        raise
else:
    register(
        id=FruityGymEnv.ENV_ID,
        entry_point='gtlo.fruityGym:FruityGymEnv',
        max_episode_steps=2500,
    )
