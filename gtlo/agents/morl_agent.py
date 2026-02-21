"""Main training entry point for gTLO experiments.

Usage::

    python gtlo/agents/morl_agent.py --config path/to/morl_config.ini

If ``--config`` is omitted the script looks for ``./morl_config.ini`` in the
current working directory.

The script reads a configuration file, constructs the environment and agent,
runs the training loop for the configured number of steps, and saves the
trained model together with CSV evaluation logs.
"""
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

import gtlo  # noqa: F401 — registers the fruity-gym-v0 Gym environment

from gtlo.agents.config_loader import (
    load_config,
    parse_deepdrawing_params,
    parse_dqn_params,
    parse_dst_params,
    parse_general_params,
    parse_morl_params,
)
from gtlo.agents.env_factory import build_dst_games, build_eval_env, build_training_env
from gtlo.fruityGym import DynamicConfigurationWrapper
from gtlo.helpers import LinearScalarizer, RewardScaler
from gtlo.sb_callbacks import MORLEvaluation, MORLEvaluationStochastic, RandomConfigurationSetter
from gtlo.sb_customizations import CnnPolicyExtendedDeepDrawing, CnnPolicyExtendedDST, MultibatchDQN


def _configure_logging():
    """Set up root logger to write INFO messages to stderr."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


log = logging.getLogger(__name__)


if __name__ == '__main__':
    import argparse
    from gym import logger as gym_logger

    _configure_logging()

    parser = argparse.ArgumentParser(description='gTLO training script')
    parser.add_argument('--config', type=str, help='Path to the config (.ini) file')
    args = parser.parse_args()
    config_path = args.config if args.config else './morl_config.ini'

    gym_logger.set_level(gym_logger.INFO)

    # ============================ load config ============================
    config = load_config(config_path)
    general = parse_general_params(config)
    morl = parse_morl_params(config)

    experiment_label = general['experiment_label']
    env_id = general['env_id']
    agent_type = general['agent_type']
    experiment_count = general['experiment_count']
    training_steps = general['training_steps']
    eval_freq = general['eval_freq']
    exp_path = general['exp_path']

    hypervolume_ref = morl['hypervolume_ref']
    weights_type = morl['weights_type']
    outer_loop = morl['outer_loop']
    weights_count = morl['weights_count']

    # Resolve environment type and parse env-specific config sections
    dst_params = None
    dd_params = None
    if env_id == '2d-deepdrawing-5ts-stressoffsetstate-v0':
        env_alias = '2d_dd_v0'
        env_type = 'deepdrawing'
        dd_params = parse_deepdrawing_params(config)
    elif env_id == 'fruity-gym-v0':
        dst_params = parse_dst_params(config)
        env_alias = dst_params['game_id']
        env_type = 'dst'
    else:
        env_alias = env_id
        env_type = None

    # ============================ set up output directory ============================
    exp_name = (
        f'{env_alias}_{agent_type}'
        f'_{datetime.now().strftime("%Y-%m-%d_%H-%M")}'
        f'_{experiment_label}'
    )
    multirun_dir = Path(f'{exp_path}/{exp_name}')
    multirun_dir.parent.mkdir(parents=True, exist_ok=True)
    multirun_dir.mkdir()

    # Archive the agent script and config for reproducibility
    shutil.copy(Path(os.path.dirname(os.path.abspath(__file__))).joinpath('morl_agent.py'),
                multirun_dir.joinpath('morl_agent.py'))
    shutil.copy(Path(config_path), multirun_dir.joinpath('config.ini'))

    run_count = experiment_count
    if outer_loop:
        run_count *= weights_count

    # ============================ pre-build DST games ============================
    # Both training and eval environments share the same game parameters, so we
    # construct them once outside the experiment loop.
    dst_game = None
    eval_dst_game = None
    if env_type == 'dst':
        dst_game, eval_dst_game = build_dst_games(dst_params)

    # ============================ main experiment loop ============================
    for experiment_i in range(run_count):
        if outer_loop:
            n_loops = experiment_i // weights_count
            weights_i = experiment_i % weights_count
            run_name = (
                f'{n_loops}/{weights_type}_{weights_i}_{env_alias}_{agent_type}'
                f'_{datetime.now().strftime("%Y-%m-%d_%H-%M")}'
            )
        else:
            run_name = f'{env_alias}_{agent_type}_{datetime.now().strftime("%Y-%m-%d_%H-%M")}'

        outdir = multirun_dir.joinpath(f'{run_name}_{experiment_i}')
        outdir.mkdir(exist_ok=True, parents=True)

        log.info("=== Experiment %d / %d  outdir: %s ===", experiment_i + 1, run_count, outdir)

        # ----------------------- build training environment ----------------------
        if env_type is None:
            raise NotImplementedError(f'environment {env_id!r} not known')

        env = build_training_env(
            env_type, env_id,
            dst_params=dst_params, dst_game=dst_game,
            dd_params=dd_params, outdir=outdir,
        )

        # ----------------------- build agent and reward manipulator ---------------
        dqn_params = parse_dqn_params(config)
        dqn_callbacks = []

        reward_scale = morl['reward_scale']
        if agent_type == 'gTLO':
            reward_manipulator = RewardScaler(reward_scale)
        elif agent_type == 'linear_dqn':
            if env_type == 'dst' and dst_params['game_id'] == 'van2014multi':
                r_min = np.array([0, -dst_params['max_episode_steps']])
                r_max = np.array([124, -1])
            elif env_type == 'deepdrawing' and env_alias == '2d_dd_v0':
                r_min = np.array([0, 0])
                r_max = np.array([1.2, 1.2])
            else:
                raise NotImplementedError(
                    f'linear_dqn reward bounds not defined for env {env_id!r}'
                )
            reward_manipulator = LinearScalarizer(min_r=r_min, max_r=r_max,
                                                  min_max_scaling=True, buffer_rewards=True)
        else:
            raise NotImplementedError(f'agent type {agent_type!r} not known')

        # ----------------------- build weight configurations --------------------
        morl_section = config['morl parameters']
        if weights_type == 'eql':
            weights_min = morl_section.getfloat('weights_min')
            weights_max = morl_section.getfloat('weights_max')
            step = (weights_max - weights_min) / (weights_count - 1)
            weights = np.arange(weights_min, weights_max + step, step)
            configurations = np.hstack([
                weights.reshape((-1, 1)),
                weights_max - weights.reshape((-1, 1)),
            ])
        elif weights_type == 'exact' and env_type == 'dst':
            treasure_vals = dst_game.get_treasure()
            t_confs = [(treasure_vals[0]) / 2]
            for i in range(1, len(treasure_vals)):
                t_confs.append((treasure_vals[i - 1] + treasure_vals[i]) / 2)
            configurations = np.ones([len(t_confs), 2])
            t_confs = np.array(t_confs) * 0.1
            configurations[:, 0] = t_confs
        else:
            raise NotImplementedError(
                f'weights type {weights_type!r} not implemented for env {env_id!r}'
            )

        if outer_loop:
            configurations = np.array([configurations[weights_i]])

        # ----------------------- wrap env with dynamic config --------------------
        scal_wrapper = DynamicConfigurationWrapper(
            env, configurations[0],
            reward_manipulator=reward_manipulator,
            manipulate_state=True,
            configurations=configurations,
            step_state=False,
        )
        env = scal_wrapper

        # ----------------------- build DQN model ---------------------------------
        genTLO = (agent_type == 'gTLO')
        policy_kwargs = {'dueling': False, 'generalizedTLO': genTLO}

        if env_type == 'deepdrawing':
            policy = CnnPolicyExtendedDeepDrawing
        elif env_type == 'dst':
            policy = CnnPolicyExtendedDST

        dqn_kwargs = {
            'exploration_initial_eps': 1.0,
            'exploration_final_eps': 0.0,
            'exploration_fraction': 0.9,
            'prioritized_replay': dqn_params['extension_priorreplay'],
            'gamma': dqn_params['gamma'],
            'double_q': False,
            'buffer_size': dqn_params['buffer_size'],
            'target_network_update_freq': dqn_params['target_network_update_freq'],
        }

        dqn_model = MultibatchDQN(
            policy, env, verbose=1,
            tensorboard_log=Path(outdir).joinpath('tensorboard_log'),
            full_tensorboard_log=True,
            policy_kwargs=policy_kwargs,
            batches_per_training=dqn_params['batches_per_training'],
            generalizedTLO=genTLO,
            learning_starts=dqn_params['learning_starts'],
            **dqn_kwargs,
        )

        # ----------------------- build evaluation callbacks ----------------------
        dynscal = RandomConfigurationSetter(configurations, scal_wrapper)
        dqn_callbacks.append(dynscal)

        eval_env = build_eval_env(
            env_type, env_id,
            dst_params=dst_params, eval_dst_game=eval_dst_game,
            dd_params=dd_params, outdir=outdir,
        )
        eval_env = DynamicConfigurationWrapper(
            eval_env, configurations[0],
            reward_manipulator=None,
            manipulate_state=True,
            step_state=False,
        )

        if env_type == 'dst':
            morleval = MORLEvaluation(
                configurations=configurations,
                eval_env=eval_env,
                n_eval_episodes=dst_params['n_eval_episodes'],
                manipulator=reward_manipulator,
                eval_freq=eval_freq,
                hypervolume_ref_point=hypervolume_ref,
                logdir=outdir,
            )
        elif env_type == 'deepdrawing':
            morleval = MORLEvaluationStochastic(
                eval_frictions=[0.014 * i for i in range(1, 10)],
                configurations=configurations,
                eval_env=eval_env,
                n_eval_episodes=1,
                manipulator=reward_manipulator,
                eval_freq=eval_freq,
                hypervolume_ref_point=hypervolume_ref,
                logdir=outdir,
            )
        dqn_callbacks.append(morleval)

        # ----------------------- train -------------------------------------------
        dqn_model.learn(training_steps, callback=dqn_callbacks)
        dqn_model.save(outdir.joinpath('model'))
        log.info("Model saved to %s", outdir.joinpath('model'))
