"""Stable-Baselines callbacks for MORL evaluation and configuration management.

Classes:
    MORLEvaluation: Evaluates the current policy across all weight configurations
        and logs hypervolume metrics.
    MORLEvaluationStochastic: Extension of MORLEvaluation that also sweeps over
        friction values (used for the Deep-Drawing environment).
    RandomConfigurationSetter: Randomly samples a new weight configuration at
        the start of each episode during training.
"""
import logging

import numpy as np
from stable_baselines.common.callbacks import BaseCallback

from fruit.utils.hypervolume import HVCalculator

from gtlo.helpers import CSVLogger, evaluate_policy

log = logging.getLogger(__name__)


class MORLEvaluation(BaseCallback):
    """Periodically evaluates the policy and logs multi-objective hypervolume.

    At every ``eval_freq`` steps the callback rolls out the policy for each
    configuration (weight vector) in ``configurations``, collects the raw
    multi-objective rewards, and computes the hypervolume of the resulting
    approximation front.

    Args:
        eval_env: Environment used for evaluation (must support
            ``set_next_configuration``).
        configurations: Array of weight vectors to evaluate.
        manipulator: Reward manipulator used to scale/scalarise rewards for
            logging purposes.
        hypervolume_ref_point: Reference point for hypervolume calculation.
        n_eval_episodes: Episodes per configuration per evaluation.
        eval_freq: Evaluation interval in environment steps.
        logdir: Directory for CSV log files.  If ``None`` no files are written.
    """

    def __init__(self,
                 eval_env,
                 configurations,
                 manipulator,
                 hypervolume_ref_point=None,
                 n_eval_episodes=1,
                 eval_freq=100,
                 logdir=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.eval_env = eval_env
        self.configurations = configurations
        self.eval_freq = eval_freq
        self.curr_episode = 0
        self.n_eval_episodes = n_eval_episodes
        self.manipulator = manipulator
        self.hypervolume_ref_point = hypervolume_ref_point if hypervolume_ref_point is not None else [0, 0]

        # Pre-compute the Pareto-front hypervolume for normalisation (if available).
        try:
            pareto_front = eval_env.unwrapped.fruit_env.game.get_pareto_solutions()
            self.pareto_hv = HVCalculator.get_volume_from_array(pareto_front, self.hypervolume_ref_point)
        except Exception as exc:
            log.warning("Could not compute reference Pareto hypervolume: %s", exc)
            self.pareto_hv = None

        self.csv_logger = None
        if logdir:
            self.csv_logger = CSVLogger(logdir.joinpath('MORL_log.csv'))
            self.detailed_logger = CSVLogger(logdir.joinpath('MORL_detail_log.csv'))

    def _on_step(self) -> bool:
        if self._check_if_eval_episode():
            front = []
            for configuration in self.configurations:
                self.eval_env.set_next_configuration(configuration)
                self.eval_env.reset()
                episode_rewards, episode_lengths = evaluate_policy(
                    self.model, self.eval_env,
                    n_eval_episodes=self.n_eval_episodes,
                    render=False,
                    deterministic=True,
                    return_episode_rewards=True,
                )
                if len(episode_rewards) == 1:
                    scaled_r = self.manipulator.manipulate(episode_rewards[0], configuration, done=True)
                    episode_rewards = episode_rewards[0]
                    front.append(episode_rewards)
                else:
                    scaled_r = [self.manipulator.manipulate(r, configuration, done=True) for r in episode_rewards]
                    episode_rewards = np.array(episode_rewards)
                    front.append(episode_rewards.mean(axis=0))

                if self.detailed_logger is not None:
                    self.detailed_logger.set_values({
                        'episode': self.curr_episode,
                        'config': configuration,
                        'r': episode_rewards,
                        'scaled_r': scaled_r,
                    })
                    self.detailed_logger.write_log()

            self.hv = HVCalculator.get_volume_from_array(front, self.hypervolume_ref_point)
            if self.csv_logger is not None:
                self.csv_logger.set_values({'episode': self.curr_episode, 'step': self.num_timesteps})
                self.csv_logger.set_values({'hvt': self.hv})
                if self.pareto_hv is not None:
                    self.csv_logger.set_values({'rel_hvt': self.hv / self.pareto_hv})
                self.csv_logger.write_log()

            if self.pareto_hv is not None:
                log.info("hvt: %.4f  pareto-hv: %.4f  hv/pareto-hv: %.4f",
                         self.hv, self.pareto_hv, self.hv / self.pareto_hv)
            else:
                log.info("hvt: %.4f", self.hv)

        return True

    def _check_if_eval_episode(self):
        self.curr_episode = len(self.locals['episode_rewards']) - 1
        return self.n_calls % self.eval_freq == 0 and self.n_calls > 0


class MORLEvaluationStochastic(MORLEvaluation):
    """MORLEvaluation extended with a sweep over friction values.

    Used for the Deep-Drawing environment, where the friction coefficient is
    an additional evaluation dimension.

    Args:
        eval_frictions: List of friction values to evaluate.
        logdir: Directory for CSV log files.
    """

    def __init__(self, eval_frictions, logdir, **kwargs):
        super().__init__(logdir=logdir, **kwargs)
        self.eval_frictions = eval_frictions

        self.multi_csv_logger = None
        if logdir:
            self.multi_csv_logger = CSVLogger(logdir.joinpath('multiMORL_log.csv'))

    def _on_step(self) -> bool:
        if self._check_if_eval_episode():
            hvs = []
            for fric in self.eval_frictions:
                self.eval_env.bypass_fric(fric)
                super()._on_step()
                hvs.append(self.hv)
            multi_hv = sum(hvs) / len(hvs)
            log.info("MultiHV %.4f | %s", multi_hv, hvs)
            self.multi_csv_logger.set_values({'multiHV': multi_hv, 'hvs': hvs})
            self.multi_csv_logger.write_log()
        return True


class RandomConfigurationSetter(BaseCallback):
    """Randomly samples a new weight configuration at the start of each episode.

    Args:
        configurations: Array of available weight vectors (shape ``[N, n_obj]``).
        scal_wrapper: The :class:`~gtlo.fruityGym.DynamicConfigurationWrapper`
            whose configuration will be updated.
    """

    def __init__(self, configurations, scal_wrapper, **kwargs):
        super().__init__(**kwargs)
        self.configurations = configurations
        self.scal_wrapper = scal_wrapper
        self.curr_configuration = None
        self._set_random_configuration()

    def _on_step(self) -> bool:
        training_env = self.locals['self'].env.unwrapped
        if training_env._is_done():
            self._set_random_configuration()
        return True

    def _set_random_configuration(self):
        w = self.configurations[np.random.choice(len(self.configurations)), :]
        self.scal_wrapper.set_next_configuration(w)
        self.curr_configuration = w
