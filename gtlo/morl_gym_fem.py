"""Gym wrapper for the multi-objective Deep-Drawing FEM environment.

The Deep-Drawing environment (``gym_fem``) exposes a scalar reward and
additional per-objective metrics in ``info``.  This wrapper extracts the
relevant reward terms and converts them into a vector reward, making the
environment compatible with the gTLO training pipeline.

The supported reward terms are:
    - ``rt_feeding``:   feeding-rate objective (sheet-metal flow).
    - ``rt_thickness``: wall-thickness objective.
    - ``rt_v_mises``:   von-Mises stress objective.

Requires:
    ``gym_fem`` — available at https://github.com/johannes-dornheim/Reinforce-FE
    Abaqus FEA software (tested on v6.14).
"""
import numpy as np
from gym import Wrapper


class DeepDrawingMORLWrapper(Wrapper):
    """Extract a vector reward from the Deep-Drawing FEM environment.

    Selects a subset of the per-step reward terms exposed in the ``info``
    dictionary and returns them as a numpy array.  Optionally zeroes out
    any negative rewards to prevent the agent from being rewarded for
    unphysical states.

    Args:
        env: The base ``gym_fem`` environment.
        r_terms: List of reward-term names to include in the vector reward.
            Must be a subset of ``{'rt_feeding', 'rt_thickness', 'rt_v_mises'}``.
        prohibit_negative_rewards: If ``True``, replace any reward vector
            containing a negative entry with an all-zero vector.
    """

    _VALID_REWARD_TERMS = {'rt_feeding', 'rt_thickness', 'rt_v_mises'}

    def __init__(self, env, r_terms, prohibit_negative_rewards=True):
        super().__init__(env)
        for r_term in r_terms:
            assert r_term in self._VALID_REWARD_TERMS, (
                f"Unknown reward term {r_term!r}. "
                f"Valid terms: {sorted(self._VALID_REWARD_TERMS)}"
            )
        self.r_terms = r_terms
        self.prohibit_negatives = prohibit_negative_rewards

    def step(self, action):
        """Step the environment and return a vector reward.

        Args:
            action: Action to execute.

        Returns:
            Tuple ``(observation, reward_vector, done, info)`` where
            ``reward_vector`` is a numpy array of shape ``(len(r_terms),)``.
        """
        o, r, done, info = self.env.step(action)
        r = np.array([info[r_term] for r_term in self.r_terms])
        if self.prohibit_negatives and np.any(r < 0):
            r = np.zeros(len(self.r_terms))
        return o, r, done, info
