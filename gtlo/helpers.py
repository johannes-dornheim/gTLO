"""Utility classes and functions for gTLO experiments.

Classes:
    RewardManipulation: Abstract base for reward pre-processing.
    LinearScalarizer: Scales, clips and linearly scalarises a vector reward.
    RewardScaler: Simple per-episode reward multiplier.
    CSVLogger: Incrementally appends rows to a CSV file.

Functions:
    evaluate_policy: Roll out a policy and return per-episode rewards.
"""
import csv
import logging
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple, Union

import gym
import numpy as np

from stable_baselines.common.vec_env import VecEnv

if TYPE_CHECKING:
    from stable_baselines.common.base_class import BaseRLModel

log = logging.getLogger(__name__)


class RewardManipulation:
    """Abstract base class for reward pre-processing.

    Args:
        min_r: Per-objective minimum reward (required when clipping or scaling).
        max_r: Per-objective maximum reward.
        clipping: Whether to clip rewards to ``[min_r, max_r]``.
        min_max_scaling: Whether to apply min-max normalisation.
        scale: Multiplicative scale applied after normalisation.
        buffer_rewards: If ``True`` accumulate per-step rewards and only
            return a non-zero reward on episode termination.
    """

    def __init__(self, min_r, max_r, clipping, min_max_scaling, scale, buffer_rewards):
        assert (not clipping and not min_max_scaling) or (min_r is not None and max_r is not None)
        self.clipping = clipping
        self.min_max_scaling = min_max_scaling
        self.min_r = min_r
        self.max_r = max_r
        self.scale = scale
        self.buffer = buffer_rewards
        self.neutral_reward = None
        self.r_buffer = None

    def manipulate(self, r, w, done):
        """Apply manipulation to reward vector ``r``.

        Args:
            r: Raw reward (scalar or array).
            w: Weight vector (configuration).
            done: Whether the episode has ended.

        Returns:
            Manipulated reward.
        """
        raise NotImplementedError

    def _preprocess(self, r, done):
        if self.buffer:
            r = self._buffer(r, done)
            if not done:
                return r

        if self.min_r is not None:
            if self.clipping:
                r = np.clip(r, self.min_r, self.max_r)
            r = (r - self.min_r) / (self.max_r - self.min_r)
        if self.scale is not None:
            r = r * self.scale
        return r

    def _buffer(self, r, done):
        self.r_buffer = r if (self.r_buffer is None) else self.r_buffer + r
        if done:
            r = self.r_buffer
            self.r_buffer = None
        else:
            r = self.neutral_reward
        return r


class LinearScalarizer(RewardManipulation):
    """Pre-processes a vector reward and scalarises it with a weight vector.

    Steps: optional clipping → min-max normalisation → scaling → dot product
    with weight vector ``w``.

    Args:
        min_r: Per-objective minimum reward.
        max_r: Per-objective maximum reward.
        clipping: Whether to clip rewards before normalisation.
        min_max_scaling: Whether to apply min-max normalisation.
        scale: Scaling factor applied after normalisation.
        buffer_rewards: Whether to accumulate rewards until episode end.
    """

    def __init__(self, min_r=None, max_r=None, clipping=True, min_max_scaling=True, scale=10, buffer_rewards=True):
        super().__init__(min_r, max_r, clipping, min_max_scaling, scale, buffer_rewards=buffer_rewards)
        self.neutral_reward = np.zeros(2)

    def manipulate(self, r, w, done):
        r = self._preprocess(r, done)
        return np.sum(r * w)


class RewardScaler(RewardManipulation):
    """Multiplies each step reward by a constant scale factor.

    Args:
        scale: Multiplicative factor.
    """

    def __init__(self, scale=1):
        self.scale = scale

    def manipulate(self, orig_r, w, done):
        return self.scale * orig_r


def evaluate_policy(
        model: "BaseRLModel",
        env: Union[gym.Env, VecEnv],
        n_eval_episodes: int = 10,
        deterministic: bool = True,
        render: bool = False,
        callback: Optional[Callable] = None,
        reward_threshold: Optional[float] = None,
        return_episode_rewards: bool = False,
        verbose: bool = True,
) -> Union[Tuple[float, float], Tuple[List[float], List[int]]]:
    """Roll out ``model`` for ``n_eval_episodes`` and return reward statistics.

    Args:
        model: Trained RL model with a ``predict`` method.
        env: Evaluation environment (single, not vectorised).
        n_eval_episodes: Number of episodes to roll out.
        deterministic: Whether to use deterministic actions.
        render: Whether to call ``env.render()`` at each step.
        callback: Optional ``callback(locals, globals)`` called at each step.
        reward_threshold: If provided, assert that mean reward exceeds this.
        return_episode_rewards: If ``True`` return per-episode reward lists
            instead of ``(mean, std)``.
        verbose: Whether to log first/last Q-values when available.

    Returns:
        ``(mean_reward, std_reward)`` or ``(episode_rewards, episode_lengths)``
        depending on ``return_episode_rewards``.
    """
    if isinstance(env, VecEnv):
        assert env.num_envs == 1, "You must pass only one environment when using this function"

    episode_rewards, episode_lengths = [], []
    for _ in range(n_eval_episodes):
        if not isinstance(env, VecEnv) or _ == 0:
            obs = env.reset()
        done, state = False, None
        episode_reward = None
        episode_length = 0
        step_idx = 0
        while not done:
            action, q_vals = model.predict(obs, state=state, deterministic=deterministic)
            obs, reward, done, _info = env.step(action)
            if q_vals is not None and isinstance(q_vals, dict) and verbose:
                if episode_reward is None:
                    log.debug("--- first step ---")
                    log.debug("%s  first q-vals (r,l,d,u): %s | qt %s | qc %s",
                              q_vals['thr'], q_vals['q'], q_vals['qt'], q_vals['qc'])
                if done:
                    log.debug("%s  last q-vals  (r,l,d,u): %s | qt %s | qc %s  r: %s",
                              q_vals['thr'], q_vals['q'], q_vals['qt'], q_vals['qc'], reward)
            step_idx += 1
            reward = np.array(reward)
            episode_reward = reward if episode_reward is None else episode_reward + reward
            if callback is not None:
                callback(locals(), globals())
            episode_length += 1
            if render:
                env.render()
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    if reward_threshold is not None:
        assert mean_reward > reward_threshold, (
            "Mean reward below threshold: {:.2f} < {:.2f}".format(mean_reward, reward_threshold)
        )
    if return_episode_rewards:
        return episode_rewards, episode_lengths
    return mean_reward, std_reward


class CSVLogger:
    """Incrementally appends rows to a CSV file.

    Handles schema evolution: if a new key is encountered that is not yet a
    column in the file, the file is rewritten with the new column added.

    Args:
        outfile: Path to the CSV file (a :class:`pathlib.Path`).
    """

    def __init__(self, outfile):
        self.file = outfile
        self._log_dict = {}
        self._log_archive = []

    def set_value(self, key, value):
        """Set a single key/value pair for the next log row."""
        self._log_dict[key] = value

    def set_values(self, value_dict):
        """Merge ``value_dict`` into the next log row."""
        self._log_dict.update(value_dict)

    def write_log(self):
        """Write the current row to the CSV file."""
        csv_keys = set()
        if self.file.exists():
            with open(self.file, 'r', newline='') as csvfile:
                reader = csv.reader(csvfile)
                try:
                    csv_keys = set(next(reader))
                except Exception:
                    pass

        if csv_keys < set(self._log_dict.keys()):
            # New columns seen — rewrite the entire file with updated header
            with open(self.file, 'w+', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, self._log_dict.keys())
                writer.writeheader()
                writer.writerows(self._log_archive)
                writer.writerow(self._log_dict)
        else:
            with open(self.file, 'a', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, self._log_dict.keys())
                writer.writerow(self._log_dict)

        self._log_archive.append(self._log_dict)
        self._log_dict = {k: None for k in self._log_dict.keys()}
