"""Gym environment wrappers for the FruitAPI-based Deep-Sea-Treasure task.

This module provides the bridge between the FruitAPI game engine and the
OpenAI Gym interface expected by stable-baselines.  The wrapper hierarchy is:

.. code-block:: text

    FruitEnvironment (FruitAPI)
        └─ FruityGymEnv          (Gym Env — base Gym adapter)
               └─ [optional] PositionStateWrapper     (replaces image with (row, col))
               └─ StaticScalarizationWrapper          (fixed weight vector, scalar reward)
               └─ DynamicConfigurationWrapper         (per-episode weight sampling, gTLO)

``NamedDeepSeaTreasure`` subclasses the FruitAPI ``DeepSeaTreasure`` class to
reproduce the exact environment configurations used in cited papers.

References:
    - Van Moffaert & Nowé (2014) "Multi-objective reinforcement learning using
      sets of pareto dominating policies", JMLR.
    - Dornheim (2022) "gTLO: A Generalized and Non-linear Multi-Objective Deep
      Reinforcement Learning Approach", arXiv:2204.04988.
"""
import logging
import os

import numpy as np
import pygame
from gym import Env
from gym.core import Wrapper
from gym.spaces.box import Box
from gym.spaces.discrete import Discrete

import fruit.envs.games.deep_sea_treasure.engine as fruitengine
from fruit.envs.games.deep_sea_treasure.engine import DeepSeaTreasure, DeepSeaTreasureConstants
from fruit.envs.games.deep_sea_treasure.sprites import TreasureSprite

log = logging.getLogger(__name__)


class FruityGymEnv(Env):
    """Gym adapter for FruitAPI environments.

    Wraps a ``FruitEnvironment`` (from the FruitAPI library) in the OpenAI Gym
    ``Env`` interface so it can be used with stable-baselines agents.

    The observation is either:
    - A pixel image reshaped to ``(H, W, 1)`` for graphical states, or
    - A discrete scalar encoded by the FruitAPI processor.

    The reward is the raw multi-objective vector returned by the FruitAPI game.

    Args:
        fruit_env: A configured ``FruitEnvironment`` instance.
    """

    ENV_ID = 'fruity-gym-v0'

    def __init__(self, fruit_env):
        self.fruit_env = fruit_env
        self.graphical_state = fruit_env.game.graphical_state
        self.action_space = self._to_gym_space(fruit_env.get_action_space())
        self.observation_space = self._to_gym_space(fruit_env.get_state_space())

    def step(self, action):
        r = self.fruit_env.step(action)
        s = self.fruit_env.get_state()
        if self.graphical_state:
            # Convert FruitAPI image to stable-baselines (H, W, C) format
            s = s.reshape(list(s.shape) + [1])
        done = self.fruit_env.is_terminal()
        return s, r, done, {}

    def reset(self):
        self.fruit_env.reset()
        s = self.fruit_env.get_state()
        if self.graphical_state:
            s = s.reshape(list(s.shape) + [1])
        return s

    def render(self, mode='human'):
        return None

    def close(self):
        pass

    def seed(self, seed=None):
        return

    def _is_done(self):
        return self.fruit_env.is_terminal()

    def _to_gym_space(self, fruit_space):
        """Convert a FruitAPI space descriptor to a Gym space."""
        if isinstance(fruit_space, list):
            raise AssertionError("Make sure to apply a FruitAPI-Processor for graphical state")
        elif fruit_space.is_discrete() and len(fruit_space.get_shape()) == 1:
            return Discrete(fruit_space.get_max() + 1)
        elif self.graphical_state:
            fs_shape = fruit_space.get_shape()
            return Box(0, 255, shape=(fs_shape[0], fs_shape[1], 1))
        else:
            raise NotImplementedError


class NamedDeepSeaTreasure(DeepSeaTreasure):
    """Deep-Sea-Treasure environment pre-configured to match published benchmarks.

    Subclasses the FruitAPI ``DeepSeaTreasure`` to reproduce the exact grid
    layouts used in related papers.  Currently supports:

    - ``'van2014multi'``: 10-column concave Pareto front from Van Moffaert &
      Nowé (2014).  Treasures: ``[1, 2, 3, 5, 8, 16, 24, 50, 74, 124]``.

    The two reward objectives are:
    1. Treasure collected (0 most steps, positive on terminal step).
    2. Step cost (−1 per step).

    Args:
        width: Number of grid columns.
        named_game: Name of the benchmark configuration, e.g. ``'van2014multi'``.
        min_depth: Minimum column depth (rows).
        min_vertical_step: Minimum vertical step size between columns.
        max_vertical_step: Maximum vertical step size between columns.
        transition_noise: Probability of a random transition.
        reward_noise: Noise added to rewards.
        front_shape: Pareto-front shape constant from ``DeepSeaTreasureConstants``.
        seed: Random seed (0–9998).  ``None`` or out-of-range → random seed.
        min_treasure: Minimum treasure value.
        max_treasure: Maximum treasure value.
        render: Whether to display the pygame window.
        speed: Pygame rendering speed.
        agent_random_location: Whether to start the agent at a random column.
        reshape_reward_weights: Optional fixed weight matrix for reward reshaping.
        is_debug: Enable FruitAPI debug output.
        graphical_state: Whether to use pixel observations.
    """

    def __init__(self, width, named_game, min_depth=3, min_vertical_step=1, max_vertical_step=3,
                 transition_noise=0., reward_noise=0.,
                 front_shape=DeepSeaTreasureConstants.CONCAVE, seed=None,
                 min_treasure=1, max_treasure=1000, render=False, speed=60,
                 agent_random_location=False, reshape_reward_weights=None,
                 is_debug=False, graphical_state=False):
        self.num_of_cols = width
        self.min_depth = min_depth
        self.min_vertical_step = min_vertical_step
        self.max_vertical_step = max_vertical_step
        self.min_treasure = min_treasure
        self.max_treasure = max_treasure
        self.depths = [min_depth] * self.num_of_cols
        self.steps = [min_depth] * self.num_of_cols
        self.agent_row = 0
        self.agent_col = 0
        self.total_steps = 0
        self.weights = reshape_reward_weights
        self.chose_weight = 0
        self.trs = [None for _ in range(width)]
        self.is_debug = is_debug
        self.log_freq = 200
        self.graphical_state = graphical_state
        self.total_score = 0
        self.total_score_2 = 0
        self.extra_col_depths = []

        if seed is None or seed < 0 or seed >= 9999:
            if seed is not None and (seed < 0 or seed >= 9999):
                log.warning("Invalid seed %s — using a random seed in [0, 9999).", seed)
            self.seed = np.random.randint(0, 9999)
            self.random_seed = True
        else:
            self.random_seed = False
            self.seed = seed
            np.random.seed(seed)

        self.agent_random = agent_random_location
        if self.agent_random:
            self.agent_col = np.random.randint(0, self.num_of_cols - 1)

        self.named_game = named_game
        if named_game == 'van2014multi':
            # Van Moffaert & Nowé (2014) JMLR benchmark configuration.
            assert self.max_treasure == 124
            assert self.min_depth == 1
            assert min_vertical_step == 0
            assert width == 10

            self.treasures = [1, 2, 3, 5, 8, 16, 24, 50, 74, 124]
            self.depths = [1, 2, 3, 4, 4, 4, 7, 7, 9, 10]
            self.num_of_rows = self.depths[-1] + 1
            for i in range(len(self.depths)):
                self.steps[i] = -(self.depths[i] + i)
            self.front_shape = DeepSeaTreasureConstants.CONCAVE

        self.transition_noise = transition_noise
        self.reward_noise = reward_noise
        self.num_of_actions = 4
        self.transition_function = self._DeepSeaTreasure__set_transitions()
        self.pareto_solutions = self._DeepSeaTreasure__get_pareto_solutions()
        self.num_of_objectives = 2
        self.rd = render
        if self.num_of_cols > 60:
            if self.rd:
                log.warning("Rendering disabled: width > 60 is not supported.")
                self.rd = False
        self.screen = None
        self.speed = speed
        self.current_path = os.path.dirname(os.path.abspath(fruitengine.__file__))
        self.width = 50 * self.num_of_cols
        self.height = int((self.width / self.num_of_cols) * self.num_of_rows)
        self.tile_width = int(self.width / self.num_of_cols)
        self.player_width = int(self.tile_width * 5 / 6)
        self.player_height = int(self.player_width * 55 / 76)
        self.sprites = pygame.sprite.Group()
        self.current_buffer = np.array([[[0, 0, 0] for _ in range(self.height)] for _ in range(self.width)])

        self._DeepSeaTreasure__init_pygame_engine()
        self._DeepSeaTreasure__generate_submarine()
        self._DeepSeaTreasure__generate_treasures()
        self._DeepSeaTreasure__render()

    # ------------------------------------------------------------------
    # Overridden FruitAPI internals
    # The methods below use Python name-mangling to override private methods
    # of the parent DeepSeaTreasure class.  This is necessary to support the
    # extra column introduced in Reymond (2021).
    # ------------------------------------------------------------------

    def is_terminal(self):
        """Return ``True`` when the agent reaches a treasure cell."""
        is_extra_col = self.agent_col >= len(self.depths)
        if not is_extra_col and self.agent_row == self.depths[self.agent_col]:
            return True
        return False

    def _DeepSeaTreasure__generate_treasures(self):
        """Draw treasure sprites onto the pygame screen buffer."""
        color_blue = (100, 100, 100)
        color_black = (0, 0, 0)
        offset = int((self.tile_width - self.player_width) / 2)
        image = pygame.image.load(self.current_path + "/graphics/treasure.png")
        if self.rd:
            image = pygame.transform.scale(image, (self.player_width, self.player_width)).convert_alpha()
        else:
            image = pygame.transform.scale(image, (self.player_width, self.player_width))

        for row in range(self.num_of_rows):
            for col in range(self.num_of_cols):
                is_extra_col = col >= len(self.depths)
                if is_extra_col or row <= self.depths[col]:
                    pygame.draw.rect(self.screen, color_blue,
                                     pygame.Rect(col * self.tile_width, row * self.tile_width,
                                                 self.tile_width - 1, self.tile_width - 1))
                    if not is_extra_col and row == self.depths[col]:
                        self.trs[col] = TreasureSprite(pos_x=col * self.tile_width + offset,
                                                       pos_y=row * self.tile_width + offset,
                                                       sprite_bg=image)
                        self.sprites.add(self.trs[col])
                else:
                    pygame.draw.rect(self.screen, color_black,
                                     pygame.Rect(col * self.tile_width, row * self.tile_width,
                                                 self.tile_width, self.tile_width))

    def _DeepSeaTreasure__get_transition(self, col, row, action):
        """Compute the next state index after taking ``action`` from ``(col, row)``."""
        new_row = row
        new_col = col
        depths = self.depths + self.extra_col_depths

        if row > depths[col]:
            return col * self.num_of_rows + row

        if action == 0:   # Right
            new_col = new_col + 1
            if new_col > self.num_of_cols - 1:
                new_col = new_col - 1

        if action == 1:   # Left
            new_col = new_col - 1
            if new_col < 0:
                new_col = 0
            elif not self._DeepSeaTreasure__is_valid(new_row, new_col):
                new_col = new_col + 1

        if action == 2:   # Down
            new_row = new_row + 1
            if new_row > depths[col]:
                new_row = new_row - 1

        if action == 3:   # Up
            new_row = new_row - 1
            if new_row < 0:
                new_row = 0

        return new_col * self.num_of_rows + new_row

    def _DeepSeaTreasure__get_pareto_solutions(self):
        """Return the known Pareto-optimal (treasure, steps) pairs, or ``None``."""
        if self.transition_noise == 0.0:
            return [[self.treasures[i], self.steps[i]]
                    for i in range(self.num_of_cols - len(self.extra_col_depths))]
        return None

    def _DeepSeaTreasure__check_reward(self):
        """Compute the two-objective reward for the current agent position."""
        col = self.agent_col
        row = self.agent_row
        objs = [0., -1.]
        is_extra_col = col >= len(self.depths)

        if not is_extra_col and row == self.depths[col]:
            objs[0] = self.treasures[col]
        self.total_score = int(self.total_score + objs[0])
        self.total_score_2 = int(self.total_score_2 + objs[1])
        if self.weights is not None:
            w = self.weights[self.chose_weight]
            return np.multiply(objs, w)
        return objs


class PositionStateWrapper(Wrapper):
    """Replace the pixel observation with a compact ``(row, col)`` position vector.

    Useful for tabular experiments or debugging.  Note that a one-hot encoding
    typically yields better performance than the raw position in tabular settings.

    Args:
        env: A :class:`FruityGymEnv` with ``graphical_state=False``.
    """

    def __init__(self, env):
        log.info("PositionStateWrapper: note that a one-hot vector representation works better in tabular settings.")
        super().__init__(env)
        assert not env.unwrapped.graphical_state, 'Position-State wrapper is meant for discrete state env'
        fruit_env = env.unwrapped.fruit_env
        new_obs_space = Box(
            np.array([0, 0]),
            np.array([fruit_env.get_processor().num_of_rows, fruit_env.get_processor().num_of_cols]),
            shape=(2,),
        )
        self.observation_space = new_obs_space
        env_ = self
        while hasattr(env_, 'env'):
            env_.env.observation_space = new_obs_space
            env_ = env_.env

    def step(self, action):
        s, r, done, info = self.env.step(action)
        return self._create_position_state(), r, done, info

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        return self._create_position_state()

    def _create_position_state(self):
        fruit_env = self.env.unwrapped.fruit_env
        return np.array([fruit_env.get_processor().agent_row, fruit_env.get_processor().agent_col])


class StaticScalarizationWrapper(Wrapper):
    """Apply a fixed linear scalarisation to the vector reward.

    Reduces a multi-objective environment to a single-objective one by
    computing ``mean(configuration * r)`` at every step.

    Args:
        env: The underlying multi-objective Gym environment.
        configuration: Weight vector (one entry per objective).
    """

    def __init__(self, env, configuration):
        self.configuration = configuration
        super().__init__(env)

    def step(self, action):
        s, r, done, info = self.env.step(action)
        r = np.mean(np.array(self.configuration) * r)
        return s, r, done, info


class DynamicConfigurationWrapper(Wrapper):
    """Append the current weight configuration to the observation and optionally
    apply a reward manipulator.

    This wrapper enables *context-conditional* policies: the agent observes
    the current weight vector as part of its state, allowing a single network
    to learn Pareto-optimal behaviour for all weight configurations
    simultaneously.

    The configuration is updated at episode boundaries via
    :meth:`set_next_configuration` (typically called by
    :class:`~gtlo.sb_callbacks.RandomConfigurationSetter`).

    **Observation augmentation** differs by environment type:

    - *Graphical state / Deep-Drawing*: an extra row is appended to the image
      tensor; weight values are stored in the first pixels of that row.
    - *Discrete state*: the weight vector is concatenated to the flat
      observation vector.

    Args:
        env: The underlying multi-objective Gym environment.
        initial_configuration: Starting weight vector.
        configurations: All possible weight vectors (used to compute
            observation-space bounds).
        reward_manipulator: Optional :class:`~gtlo.helpers.RewardManipulation`
            instance applied to each step reward.
        manipulate_state: Whether to append the configuration to observations.
        step_state: Whether to also append the within-episode step count.
        max_time_steps: Maximum episode length (used for step-state bounds).

    Note:
        The observation-space update propagates through the entire wrapper
        stack, which may cause issues if inner wrappers rely on the original
        observation space internally.
    """

    def __init__(self, env, initial_configuration, configurations=None, reward_manipulator=None,
                 manipulate_state=True, step_state=False, max_time_steps=50):
        self.configuration = initial_configuration
        self.next_configuration = self.configuration
        super().__init__(env)
        self.manipulate_state = manipulate_state
        self.reward_manipulator = reward_manipulator
        self.step_state = step_state
        self.steps = 0

        if manipulate_state:
            unwr = self.env.unwrapped
            if unwr.ENV_ID in ['2d-deepdrawing-5ts-stressstate-v0', '2d-deepdrawing-5ts-stressoffsetstate-v0'] \
                    or unwr.graphical_state:
                # Graphical: append an extra row to the image tensor
                new_shape = (unwr.observation_space.shape[0] + 1,
                             unwr.observation_space.shape[1],
                             unwr.observation_space.shape[2])
                new_obs_space = Box(low=0, high=255, shape=new_shape)
            else:
                # Flat vector: concatenate configuration values
                new_shape = (unwr.observation_space.shape[0] + len(self.configuration),)
                min_cfg = np.array(configurations).min()
                max_cfg = np.array(configurations).max()
                new_low = np.concatenate([unwr.observation_space.low,
                                          np.array([min_cfg, min_cfg])])
                new_high = np.concatenate([unwr.observation_space.high,
                                           np.array([max_cfg, max_cfg])])
                if self.step_state:
                    new_shape = (new_shape[0] + 1,)
                    new_low = np.append(new_low, 0)
                    new_high = np.append(new_high, max_time_steps)
                new_obs_space = Box(new_low, new_high, shape=new_shape)

            self.observation_space = new_obs_space
            env_ = self
            while hasattr(env_, 'env'):
                env_.env.observation_space = new_obs_space
                env_ = env_.env

    def step(self, action):
        s, r_, done, info = self.env.step(action)
        r = np.array(r_)
        w = np.array(self.configuration)
        if self.reward_manipulator is not None:
            r = self.reward_manipulator.manipulate(r, w, done)
        self.steps += 1
        if done:
            self.steps = 0
        if self.manipulate_state:
            s = self._manipulate_state(s)
        return s, r, done, info

    def reset(self, **kwargs):
        """Reset the environment and switch to the queued configuration."""
        self.configuration = self.next_configuration
        s = self.env.reset(**kwargs)
        if self.manipulate_state:
            s = self._manipulate_state(s)
        return s

    def set_next_configuration(self, configuration):
        """Queue a new weight vector to be applied at the next episode reset.

        Args:
            configuration: Weight vector to switch to.
        """
        self.next_configuration = configuration

    def _manipulate_state(self, s):
        """Append the current configuration to observation ``s``."""
        unwr = self.env.unwrapped
        if unwr.ENV_ID in ['2d-deepdrawing-5ts-stressstate-v0', '2d-deepdrawing-5ts-stressoffsetstate-v0'] \
                or unwr.graphical_state:
            # Graphical: store configuration values in first pixels of extra row
            config_column = np.zeros((s.shape[1], s.shape[2]))
            for i, c in enumerate(self.configuration):
                config_column[i, 0] = c
            s = np.append(s, config_column).reshape(unwr.observation_space.shape)
            return s
        else:
            s = np.concatenate((s, self.configuration))
            if self.step_state:
                s = np.append(s, self.steps)
            return s
